"""Discrete-diffusion Transformer for diploid genotype tokens."""

import torch
import torch.nn as nn

# Diploid SNP-token vocabulary:
# 0..9 = the ten diploid combinations; 10 = [MASK]
bp_combos = ("AG", "AT", "AC", "AA", "CC", "GG", "TT", "TC", "TG", "CG")
MASK_TOKEN_ID = len(bp_combos)
VOCAB_SIZE = len(bp_combos) + 1          # 10 genotypes + [MASK]
GENOTYPE_VOCAB_SIZE = len(bp_combos)     # real genotype tokens only


def get_device(device=None):
    """Return a torch.device (CUDA if available unless one is given)."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DNATransformer(nn.Module):
    """Transformer discrete-diffusion denoiser for diploid genotype tokens.

    Example
    -------
    >>> DNA_Diffusion = DNATransformer(timesteps=200, d_model=256, n_heads=8,
    ...                                n_layers=6, max_length=SEQ_LENGTH)
    """

    def __init__(self, max_length, vocab_size=VOCAB_SIZE, d_model=256, n_heads=8,
                 n_layers=6, timesteps=200, dropout=0.1):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_length = max_length
        self.timesteps = timesteps

        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_length, d_model)
        self.time_embedding = nn.Sequential(
            nn.Embedding(timesteps + 1, d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, norm_first=True, activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.final_norm = nn.LayerNorm(d_model)
        self.output_layer = nn.Linear(d_model, vocab_size - 1)  # real genotype tokens only

    def forward(self, x_t, t):
        # x_t: (batch, sequence_length), token IDs including MASK_TOKEN_ID
        if x_t.ndim != 2:
            raise ValueError("x_t must have shape (batch, sequence_length)")
        b, length = x_t.shape
        if length > self.max_length:
            raise ValueError(f"Sequence length {length} exceeds max_length={self.max_length}")
        positions = torch.arange(length, device=x_t.device).unsqueeze(0)
        h = self.token_embedding(x_t) + self.position_embedding(positions)
        t_emb = self.time_embedding(t.long()).unsqueeze(1)
        h = self.transformer(h + t_emb)
        return self.output_layer(self.final_norm(h))  # (B, L, vocab_size - 1)

    def corrupt(self, x_0, t, mask_token_id=MASK_TOKEN_ID):
        """Mask-rate grows linearly with t; selected sites use 80% MASK,
        10% random genotype replacement, 10% unchanged (BERT-style mixture).
        Returns x_t and a boolean training-loss mask."""
        batch, length = x_0.shape
        rate = (t.float() / self.timesteps).clamp(0, 1).unsqueeze(1)
        selected = torch.rand((batch, length), device=x_0.device) < rate
        draw = torch.rand((batch, length), device=x_0.device)
        x_t = x_0.clone()

        use_mask = selected & (draw < 0.80)
        use_random = selected & (draw >= 0.80) & (draw < 0.90)
        x_t[use_mask] = mask_token_id

        random_tokens = torch.randint(0, self.vocab_size - 1, x_0.shape, device=x_0.device)
        x_t[use_random] = random_tokens[use_random]
        # remaining selected positions stay unchanged, but remain part of the loss
        return x_t, selected
