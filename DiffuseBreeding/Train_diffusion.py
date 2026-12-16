"""Train the discrete DNA diffusion model with a single call."""

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from .DNADiffusion import get_device
from .encoder_to_tensor import PreparedData, as_token_tensor


def train_diffusion(model, data, epochs=10, batch_size=16, lr=2e-4,
                    weight_decay=1e-4, max_grad_norm=1.0, device=None, verbose=True):
    """Train `model` (a DNATransformer) in place and return the list of epoch losses.

    data: PreparedData, genotype-string DataFrame, token tensor, or a DataLoader
          that yields token batches.
    """
    device = get_device(device)
    model.to(device)
    timesteps = model.timesteps

    if isinstance(data, PreparedData):
        data = data.token_tensor
    if isinstance(data, DataLoader):
        train_loader = data
    else:
        tokens = as_token_tensor(data)
        if tokens.shape[1] > model.max_length:
            raise ValueError(f"Data has {tokens.shape[1]} SNPs but model max_length="
                             f"{model.max_length}")
        train_loader = DataLoader(tokens, batch_size=batch_size, shuffle=True,
                                  pin_memory=(device.type == "cuda"))

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    if verbose:
        print(f"Training discrete DNA diffusion on {device} for {epochs} epochs...")
    model.train()
    history = []

    for epoch in range(epochs):
        epoch_loss, batches = 0.0, 0
        for batch in train_loader:
            batch = batch.to(device, non_blocking=True)
            t = torch.randint(1, timesteps + 1, (batch.size(0),), device=device)
            x_t, loss_mask = model.corrupt(batch, t)
            logits = model(x_t, t)  # (B, L, vocab_size - 1)

            # Train on selected/corrupted positions only. Safe fallback for rare
            # batches where no positions were selected.
            if loss_mask.any():
                loss = F.cross_entropy(logits[loss_mask], batch[loss_mask])
            else:
                loss = F.cross_entropy(logits.reshape(-1, model.vocab_size - 1),
                                       batch.reshape(-1))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            optimizer.step()
            epoch_loss += loss.item()
            batches += 1

        history.append(epoch_loss / max(batches, 1))
        if verbose:
            print(f"Epoch {epoch+1}/{epochs} | loss={history[-1]:.4f}")

    return history
