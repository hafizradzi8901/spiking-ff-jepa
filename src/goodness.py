"""Goodness functions and negative-pair generation for Forward-Forward.

In Hinton's original FF, each layer is trained so that *positive* inputs
(real data with the correct label embedded) make its activations large, and
*negative* inputs (real data with a wrong label, or generated junk) make its
activations small. The per-layer loss is symmetric softplus around a
threshold theta.

For our SNN-JEPA hybrid we adopt the same pattern but the "label embedded
in the input" is the candidate target token c_candidate, appended to the
context sequence: input = [a, b, =, c_candidate].

This is the joint-embedding move: each layer sees context AND candidate
together. A wrong candidate produces inputs that the layer should reject.
"""
from __future__ import annotations

import torch

from src.snn_frontend import pool_spikes


def goodness(spikes: torch.Tensor) -> torch.Tensor:
    """Per-sample goodness = mean squared spike rate over (S, D).

    spikes: [T, B, S, D]
    returns: [B] scalar per sample.
    """
    rate = pool_spikes(spikes)              # [B, D] -- already pooled over S, T
    return rate.pow(2).mean(dim=-1)         # [B]


def goodness_no_seq_pool(spikes: torch.Tensor) -> torch.Tensor:
    """Variant that mean-pools time only (keeps sequence dim): for diagnostics."""
    rate = spikes.mean(dim=0)               # [B, S, D]
    return rate.pow(2).mean(dim=(-2, -1))   # [B]


def ff_layer_loss(g_pos: torch.Tensor, g_neg: torch.Tensor, theta: float):
    """Symmetric softplus loss; pushes g_pos above theta, g_neg below.

    Returns (total_loss, gap) where gap = g_pos.mean() - g_neg.mean().
    """
    pos = torch.nn.functional.softplus(theta - g_pos).mean()
    neg = torch.nn.functional.softplus(g_neg - theta).mean()
    gap = g_pos.mean() - g_neg.mean()
    return pos + neg, gap.detach()


def make_negative_targets(true_targets: torch.Tensor, vocab_p: int) -> torch.Tensor:
    """Replace each target c with a random c' != c.

    true_targets: [B] integer tokens in [0, vocab_p).
    """
    B = true_targets.shape[0]
    offsets = torch.randint(1, vocab_p, (B,), device=true_targets.device)
    return (true_targets + offsets) % vocab_p
