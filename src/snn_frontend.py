"""Stackable SNN encoder layers.

Each SNNLayer = Linear projection followed by an LIF neuron model unrolled
over T timesteps. The layer accepts a spike train [T, B, ..., D_in] and
produces another spike train [T, B, ..., D_out]. Residual connections are
added when D_in == D_out.

We expose .forward() (whole-trajectory) AND .layer_forward() (single layer
applied to a pre-computed spike train) so that both end-to-end backprop
and the layer-wise FF trainer can use the same module.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
from norse.torch.functional.lif import LIFParameters
from norse.torch.module.lif import LIFCell

from src.config import SNNConfig


class SNNLayer(nn.Module):
    def __init__(self, dim_in: int, dim_out: int, snn_cfg: SNNConfig):
        super().__init__()
        self.cfg = snn_cfg
        self.proj = nn.Linear(dim_in, dim_out)
        self.lif = LIFCell(
            p=LIFParameters(
                tau_mem_inv=torch.as_tensor(1000.0 / snn_cfg.tau_mem),
                tau_syn_inv=torch.as_tensor(1000.0 / snn_cfg.tau_syn),
                v_th=torch.as_tensor(snn_cfg.v_th),
                alpha=torch.as_tensor(snn_cfg.surrogate_beta),
            )
        )
        self.residual = (dim_in == dim_out)

    def forward(self, spikes_in: torch.Tensor) -> torch.Tensor:
        # spikes_in: [T, B, ..., D_in]
        T = spikes_in.shape[0]
        leading = spikes_in.shape[1:-1]    # (B, ...) e.g. (B, S)
        D_in = spikes_in.shape[-1]
        flat = spikes_in.reshape(T, -1, D_in)
        state = None
        out = []
        for t in range(T):
            current = self.proj(flat[t])
            z, state = self.lif(current, state)
            if self.residual:
                z = z + flat[t]
            out.append(z)
        out = torch.stack(out, dim=0)
        return out.reshape(T, *leading, -1)


class SNNStack(nn.Module):
    """Sequence of SNNLayer modules. Iterate .layers for FF training."""

    def __init__(self, dims: List[int], snn_cfg: SNNConfig):
        super().__init__()
        assert len(dims) >= 2, "need at least one layer (in_dim, out_dim)"
        self.layers = nn.ModuleList([
            SNNLayer(dims[i], dims[i + 1], snn_cfg)
            for i in range(len(dims) - 1)
        ])

    def forward(self, spikes: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            spikes = layer(spikes)
        return spikes


def pool_spikes(spikes: torch.Tensor) -> torch.Tensor:
    """[T, B, S, D] -> [B, D] by mean-pooling over time AND sequence."""
    return spikes.mean(dim=(0, 2))


def pool_spikes_time_only(spikes: torch.Tensor) -> torch.Tensor:
    """[T, B, ..., D] -> [B, ..., D] by mean-pooling over time only."""
    return spikes.mean(dim=0)
