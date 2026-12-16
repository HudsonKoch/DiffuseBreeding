"""Turn a genotype table (strings like 'AG', 'AA', ...) into tensors and data loaders.

Two representations are produced, exactly as in the notebook:
  * one-hot  : OneHotEncoder -> float32 tensor -> DataLoader(batch_size=32)
  * tokens   : integer IDs (0..9, see bp_combos) -> long tensor -> DataLoader(batch_size=16)
               This is the representation the diffusion model and the phenotype
               predictor are actually trained on.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import OneHotEncoder
from torch.utils.data import DataLoader

from .DNADiffusion import bp_combos

CHAR_TO_ID = {combo: i for i, combo in enumerate(bp_combos)}


@dataclass
class PreparedData:
    onehot_tensor: torch.Tensor      # (n_individuals, n_snps * categories) float32
    onehot_loader: DataLoader
    token_tensor: torch.Tensor       # (n_individuals, n_snps) long, values 0..9
    token_loader: DataLoader
    seq_length: int                  # number of SNPs (use as max_length)
    encoder: OneHotEncoder


def genotypes_to_tokens(data):
    """DataFrame / array of genotype strings -> LongTensor of token IDs (0..9)."""
    arr = pd.DataFrame(data).to_numpy(dtype=object)
    unknown = set(np.unique(arr.astype(str))) - set(CHAR_TO_ID)
    if unknown:
        raise ValueError(
            f"Unrecognised genotype values {sorted(unknown)[:10]}; expected one of {bp_combos}"
        )
    ids = np.vectorize(CHAR_TO_ID.__getitem__, otypes=[np.int64])(arr)
    return torch.tensor(ids, dtype=torch.long)


def as_token_tensor(data: Any):
    """Accept PreparedData, a token tensor/array, or a genotype-string table."""
    if isinstance(data, PreparedData):
        return data.token_tensor
    if isinstance(data, torch.Tensor):
        return data.long()
    arr = pd.DataFrame(data).to_numpy()
    if np.issubdtype(arr.dtype, np.integer):
        return torch.tensor(arr, dtype=torch.long)
    return genotypes_to_tokens(data)


def encoder_and_tensor(data, onehot_batch_size=32, token_batch_size=16, shuffle=True):
    """Give it a genotype DataFrame (strings such as 'AG'); get tensors + loaders back.

    >>> prepared = encoder_and_tensor(practice_pop)
    >>> SEQ_LENGTH = prepared.seq_length
    >>> prepared.token_tensor   # what the models train on
    """
    df = pd.DataFrame(data)
    token_tensor = genotypes_to_tokens(df)

    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    onehot = torch.tensor(encoder.fit_transform(df.to_numpy()), dtype=torch.float32)

    pin = torch.cuda.is_available()
    return PreparedData(
        onehot_tensor=onehot,
        onehot_loader=DataLoader(onehot, batch_size=onehot_batch_size, shuffle=shuffle),
        token_tensor=token_tensor,
        token_loader=DataLoader(token_tensor, batch_size=token_batch_size,
                                shuffle=shuffle, pin_memory=pin),
        seq_length=df.shape[1],
        encoder=encoder,
    )
