"""Modular arithmetic dataset: c = (a + b) mod p.

Token vocabulary: integers 0..p-1, plus a sentinel "=" token at index p.
Sequence layout: [a, b, =] -> target c. We expose three tensors:

    inputs[i]  = (a, b, =)         shape [N, 3]
    targets[i] = c                 shape [N]

Standard grokking split (Power et al. 2022): hold out a fraction of the
(a, b) pairs entirely. Memorisation happens fast on the train split;
generalisation to the held-out pairs is the phase transition we want to see.
"""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset


EQ_TOKEN_OFFSET = 0  # "=" token index = p


def vocab_size(p: int) -> int:
    """Total token count: p digits + '=' sentinel + MASK sentinel."""
    return p + 2


def eq_token(p: int) -> int:
    return p


def mask_token(p: int) -> int:
    """Sentinel used in the candidate slot when we want the model to PREDICT
    rather than score a known candidate. Lives at index p+1."""
    return p + 1


def mask_candidate(context_tokens: torch.Tensor, p: int) -> torch.Tensor:
    """Build [B, 4] = [a, b, =, MASK] by appending a MASK column to the
    [B, 3] context tensor. The 4-token sequence matches what FFEncoder
    expects; the MASK occupies the candidate slot we'd normally fill with c."""
    B = context_tokens.shape[0]
    mask_col = torch.full(
        (B, 1), mask_token(p),
        dtype=context_tokens.dtype, device=context_tokens.device,
    )
    return torch.cat([context_tokens, mask_col], dim=1)


def build_dataset(p: int, train_frac: float, seed: int = 0):
    """Return (train_inputs, train_targets, val_inputs, val_targets)."""
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    c = (a + b) % p
    eq = torch.full_like(a, fill_value=eq_token(p))
    inputs = torch.stack([a, b, eq], dim=1)        # [p*p, 3]
    targets = c                                     # [p*p]

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(inputs.size(0), generator=g)
    n_train = int(train_frac * inputs.size(0))
    train_idx, val_idx = perm[:n_train], perm[n_train:]

    return (
        inputs[train_idx],
        targets[train_idx],
        inputs[val_idx],
        targets[val_idx],
    )


def make_loaders(p: int, train_frac: float, batch_size: int, seed: int = 0):
    train_in, train_tgt, val_in, val_tgt = build_dataset(p, train_frac, seed)
    train_ds = TensorDataset(train_in, train_tgt)
    val_ds = TensorDataset(val_in, val_tgt)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, drop_last=False
    )
    return train_loader, val_loader
