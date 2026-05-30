"""Token -> spike train encoder.

We deliberately do *not* Poisson-encode integer tokens directly: for a
symbolic task like modular arithmetic, the integer identity is everything,
and Poisson rates throw away too much of it. Instead:

    token (int) -> learned dense embedding -> LIF layer over T timesteps
                -> spike train [T, B, D]

The LIF layer is driven by the same constant input across timesteps (the
embedding), so the spike pattern is a deterministic function of the
embedding and the LIF state dynamics. This gives the SNN front-end an
opportunity to *learn* an encoding rather than have one imposed on it.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from norse.torch.functional.lif import LIFParameters
from norse.torch.module.lif import LIFCell

from src.config import SNNConfig


class TokenSpikeEncoder(nn.Module):
    """Embed integer tokens and unroll a LIF layer to produce spike trains.

    Output shape: [T, B, S, D] where
      T = timesteps, B = batch, S = sequence length, D = embed_dim.
    """

    def __init__(self, vocab_size: int, snn_cfg: SNNConfig):
        super().__init__()
        self.cfg = snn_cfg
        self.embed = nn.Embedding(vocab_size, snn_cfg.embed_dim)
        nn.init.normal_(self.embed.weight, std=snn_cfg.embed_init_std)
        self.lif = LIFCell(
            p=LIFParameters(
                tau_mem_inv=torch.as_tensor(1000.0 / snn_cfg.tau_mem),
                tau_syn_inv=torch.as_tensor(1000.0 / snn_cfg.tau_syn),
                v_th=torch.as_tensor(snn_cfg.v_th),
                alpha=torch.as_tensor(snn_cfg.surrogate_beta),
            )
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: [B, S]  ->  embed: [B, S, D]
        emb = self.embed(tokens)
        B, S, D = emb.shape
        # drive LIF with the same embedding every timestep, batched over (B*S)
        flat = emb.reshape(B * S, D)
        state = None
        spikes = []
        for _ in range(self.cfg.timesteps):
            z, state = self.lif(flat, state)
            spikes.append(z)
        spikes = torch.stack(spikes, dim=0)            # [T, B*S, D]
        return spikes.reshape(self.cfg.timesteps, B, S, D)


def rate_readout(spikes: torch.Tensor) -> torch.Tensor:
    """Mean spike rate over the time axis (axis 0). [T,...] -> [...]."""
    return spikes.mean(dim=0)
