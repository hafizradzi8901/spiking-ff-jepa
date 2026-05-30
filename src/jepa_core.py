"""JEPA core: context encoder, EMA target encoder, predictor.

The JEPA pattern (LeCun, Meta AI 2023) trains a model to predict a target
representation rather than raw data. To prevent representational collapse
without contrastive negatives, the *target* encoder is an exponential
moving average of the *context* encoder's weights (BYOL/V-JEPA convention).

We also expose a VICReg-style anti-collapse regulariser for use during
backprop training (in the FF variant the negative pass plays the same role,
but the regulariser is cheap and acts as belt-and-suspenders).

This module is FF-friendly: the predictor and both encoders are decomposed
into a list of per-layer SNN modules so the FF trainer can step them
independently.
"""
from __future__ import annotations

import copy
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import JEPAConfig, SNNConfig
from src.encoding import TokenSpikeEncoder
from src.snn_frontend import SNNStack, pool_spikes


class JEPAEncoder(nn.Module):
    """Token spike encoder + SNN stack + spatiotemporal pooling -> embedding."""

    def __init__(self, vocab_size: int, snn_cfg: SNNConfig, jepa_cfg: JEPAConfig):
        super().__init__()
        self.tok_encoder = TokenSpikeEncoder(vocab_size, snn_cfg)
        dims = [snn_cfg.embed_dim] + [jepa_cfg.embed_dim] * jepa_cfg.n_layers
        self.stack = SNNStack(dims, snn_cfg)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        spikes = self.tok_encoder(tokens)              # [T, B, S, D]
        spikes = self.stack(spikes)                    # [T, B, S, D']
        return pool_spikes(spikes)                     # [B, D']

    def forward_with_layer_outputs(self, tokens: torch.Tensor):
        """Return (final_embedding, [per-layer pooled outputs])."""
        spikes = self.tok_encoder(tokens)
        per_layer = []
        for layer in self.stack.layers:
            spikes = layer(spikes)
            per_layer.append(pool_spikes(spikes))
        return per_layer[-1], per_layer


class Predictor(nn.Module):
    """Tiny MLP from context embedding to predicted target embedding."""

    def __init__(self, embed_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class JEPACore(nn.Module):
    """Context encoder + EMA target encoder + predictor."""

    def __init__(self, vocab_size: int, snn_cfg: SNNConfig, jepa_cfg: JEPAConfig):
        super().__init__()
        self.cfg = jepa_cfg
        self.context_encoder = JEPAEncoder(vocab_size, snn_cfg, jepa_cfg)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.predictor = Predictor(jepa_cfg.embed_dim, jepa_cfg.hidden_dim)

    @torch.no_grad()
    def update_target_ema(self) -> None:
        m = self.cfg.ema_momentum
        for p_ctx, p_tgt in zip(
            self.context_encoder.parameters(), self.target_encoder.parameters()
        ):
            p_tgt.mul_(m).add_(p_ctx.detach(), alpha=1.0 - m)

    def forward(self, context_tokens: torch.Tensor, target_tokens: torch.Tensor):
        ctx = self.context_encoder(context_tokens)
        with torch.no_grad():
            tgt = self.target_encoder(target_tokens)
        pred = self.predictor(ctx)
        return pred, tgt, ctx


def vicreg_loss(z: torch.Tensor, var_w: float, cov_w: float, eps: float = 1e-4):
    """Variance + covariance terms of VICReg (no invariance term — JEPA's
    own prediction loss already plays that role).

    z: [B, D] embeddings.
    """
    B, D = z.shape
    # variance: hinge-loss pushing per-dim std towards 1
    std = torch.sqrt(z.var(dim=0) + eps)
    var_loss = F.relu(1.0 - std).mean()
    # covariance: off-diagonal of cov matrix should be small
    z_centered = z - z.mean(dim=0, keepdim=True)
    cov = (z_centered.T @ z_centered) / max(B - 1, 1)
    off_diag_sq = (cov - torch.diag(torch.diagonal(cov))).pow(2).sum()
    cov_loss = off_diag_sq / D
    return var_w * var_loss + cov_w * cov_loss
