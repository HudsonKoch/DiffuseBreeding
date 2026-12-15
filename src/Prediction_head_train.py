"""Phenotype predictor ("oracle") on genotype tokens, trained with a single call."""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split

from .DNADiffusion import GENOTYPE_VOCAB_SIZE, get_device
from .encoder_to_tensor import as_token_tensor


class AttentionBasedPredictor(nn.Module):
    """Attention-based phenotype predictor without adaptive pooling.

    y_mean / y_std (set by train_prediction_head) are stored as buffers so the
    predictor carries its own phenotype scale; predict() returns raw units.
    """

    def __init__(self, max_length, vocab_size=GENOTYPE_VOCAB_SIZE,
                 d_model=128, num_heads=4, dropout=0.15):
        super().__init__()
        self.max_length = max_length
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(max_length, d_model)
        self.attention = nn.MultiheadAttention(d_model, num_heads, batch_first=True,
                                               dropout=dropout)
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Sequential(
            nn.Linear(d_model * max_length, 256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(128, 1),
        )
        self.register_buffer("y_mean", torch.tensor(0.0))
        self.register_buffer("y_std", torch.tensor(1.0))

    def _encode(self, emb):
        positions = torch.arange(emb.shape[1], device=emb.device).unsqueeze(0)
        emb = emb + self.pos_embedding(positions)
        attn, _ = self.attention(emb, emb, emb, need_weights=False)
        h = self.norm(emb + attn)
        return self.fc(h.flatten(start_dim=1)).squeeze(-1)  # keep all SNP positions

    def forward(self, x):
        return self._encode(self.embedding(x.long()))

    def forward_soft(self, probabilities):
        """probabilities: (B, L, vocab_size) -> differentiable standardized prediction."""
        return self._encode(probabilities @ self.embedding.weight)

    @torch.no_grad()
    def predict(self, tokens, batch_size=256):
        """Raw-scale phenotype predictions (numpy) for token IDs (n, L)."""
        was_training = self.training
        self.eval()
        device = self.y_mean.device
        out = [self(tokens[i:i + batch_size].to(device)).cpu()
               for i in range(0, len(tokens), batch_size)]
        self.train(was_training)
        out = torch.cat(out)
        return (out * self.y_std.cpu() + self.y_mean.cpu()).numpy()


def train_prediction_head(genotypes, phenotypes, d_model=128, num_heads=4, dropout=0.15,
                          lr=1e-3, weight_decay=1e-4, batch_size=64, val_batch_size=128,
                          val_fraction=0.2, max_epochs=150, patience=20, seed=42,
                          vocab_size=GENOTYPE_VOCAB_SIZE, device=None, verbose=True):
    """Train the phenotype predictor from genotypes + phenotypes.

    genotypes : genotype-string DataFrame, token tensor/array, or PreparedData
    phenotypes: 1-D array-like (one value per individual, same order)

    Returns (predictor, info). `info` holds y_mean, y_std, best_val_mse, val_rmse_raw,
    history, and the validation split (x_val, y_val raw) for later checks.
    """
    device = get_device(device)
    x_all = as_token_tensor(genotypes).long()
    y_all = torch.as_tensor(np.asarray(phenotypes, dtype=np.float32)).flatten()
    if len(x_all) != len(y_all):
        raise ValueError(f"{len(x_all)} genotype rows but {len(y_all)} phenotypes")
    if torch.isnan(y_all).any():
        raise ValueError("phenotypes contain NaN")

    n, num_snps = x_all.shape
    if verbose:
        print("Individuals:", n, "| SNPs per individual:", num_snps,
              "| Vocabulary size:", vocab_size)

    # Train / validation split (same procedure as the notebook)
    dataset = TensorDataset(x_all, y_all)
    train_size = int((1 - val_fraction) * n)
    train_ds, val_ds = random_split(dataset, [train_size, n - train_size],
                                    generator=torch.Generator().manual_seed(seed))
    x_tr, y_tr = x_all[train_ds.indices], y_all[train_ds.indices]
    x_val, y_val = x_all[val_ds.indices], y_all[val_ds.indices]

    # Standardize phenotype using training statistics
    y_mean = y_tr.mean()
    y_std = y_tr.std().clamp(min=1e-6)
    y_tr_s = (y_tr - y_mean) / y_std
    y_val_s = (y_val - y_mean) / y_std

    train_loader = DataLoader(TensorDataset(x_tr, y_tr_s), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(x_val, y_val_s), batch_size=val_batch_size,
                            shuffle=False)

    predictor = AttentionBasedPredictor(
        max_length=num_snps, vocab_size=vocab_size, d_model=d_model,
        num_heads=num_heads, dropout=dropout,
    ).to(device)
    predictor.y_mean.fill_(float(y_mean))
    predictor.y_std.fill_(float(y_std))

    optimizer = optim.AdamW(predictor.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.MSELoss()

    best_val_loss, best_state, bad_epochs = float("inf"), None, 0
    history = []

    for epoch in range(max_epochs):
        predictor.train()
        total = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(predictor(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(predictor.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        train_loss = total / len(train_loader)

        predictor.eval()
        val_loss = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(device), by.to(device)
                val_loss += criterion(predictor(bx), by).item()
        val_loss /= len(val_loader)
        history.append((train_loss, val_loss))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in predictor.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1

        if verbose and (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1:3d} | Train MSE={train_loss:.4f} | Val MSE={val_loss:.4f}")
        if bad_epochs >= patience:
            if verbose:
                print(f"\nEarly stopping at epoch {epoch+1}")
            break

    predictor.load_state_dict(best_state)
    predictor.to(device)
    predictor.eval()

    val_rmse_raw = (best_val_loss ** 0.5) * float(y_std)
    if verbose:
        print("\nTraining complete.")
        print(f"Best validation MSE (standardized): {best_val_loss:.4f}")
        print(f"Best validation RMSE (original phenotype scale): {val_rmse_raw:.4f}")

    info = dict(y_mean=float(y_mean), y_std=float(y_std), best_val_mse=best_val_loss,
                val_rmse_raw=val_rmse_raw, history=history,
                x_val=x_val, y_val=y_val, val_indices=list(val_ds.indices),
                train_indices=list(train_ds.indices))
    return predictor, info
