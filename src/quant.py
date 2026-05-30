"""4-bit weight quantization with quantization-aware training (QAT).

We do *fake* quantization: master weights stay in fp32 (so the optimizer can
make small continuous updates), but every forward pass quantizes them to int4
before the matmul. The straight-through estimator (STE) lets gradients flow
back to the master weights as if no rounding happened. This is the standard
QAT recipe — see e.g. Krishnamoorthi 2018, Choi et al. 2018.

Quantization scheme:
  - **Symmetric int4** with levels {-7, -6, ..., 6, 7} (15 levels, no offset).
  - **Per-output-channel scale** (one scale per row of the weight matrix).
    More accurate than per-tensor at no real cost.
  - Bias kept in fp32 (it's tiny; quantizing biases hurts more than it helps).

Why FF + 4-bit is a natural pairing:
  - FF has no long backprop chain, so quantization error doesn't accumulate
    across layers the way it does in deep backprop nets.
  - Each layer's local optimizer can compensate for its own quant error
    independently of the others.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FakeQuantSTE(torch.autograd.Function):
    """Round-and-clip in the forward pass; pass-through gradient in backward."""

    @staticmethod
    def forward(ctx, w: torch.Tensor, scale: torch.Tensor, qmax: int):
        # w: [out, in], scale: [out, 1]
        q = torch.round(w / scale).clamp(-qmax, qmax)
        return q * scale

    @staticmethod
    def backward(ctx, grad_output):
        # straight-through: gradient w.r.t. w is the incoming gradient,
        # gradient w.r.t. scale and qmax is None.
        return grad_output, None, None


class Int4Linear(nn.Linear):
    """nn.Linear that fake-quantizes its weight to int4 on every forward.

    Drop-in replacement for nn.Linear in any module. Bias stays fp32.
    """

    QMAX = 7  # signed int4 in {-7..7}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # per-output-channel scale; recomputed each forward so it tracks the
        # current weight magnitudes during training
        scale = self.weight.detach().abs().amax(dim=1, keepdim=True) / self.QMAX
        scale = scale.clamp(min=1e-8)
        w_q = FakeQuantSTE.apply(self.weight, scale, self.QMAX)
        return F.linear(x, w_q, self.bias)


def count_unique_weight_levels(linear: nn.Linear) -> int:
    """Sanity check: how many distinct values does this layer's weight take?
    For a properly quantized Int4Linear this should be small (≤ 15 per row,
    and ≤ ~15 * out_features overall though usually fewer due to sharing)."""
    if isinstance(linear, Int4Linear):
        scale = linear.weight.detach().abs().amax(dim=1, keepdim=True) / linear.QMAX
        scale = scale.clamp(min=1e-8)
        q = torch.round(linear.weight.detach() / scale).clamp(-linear.QMAX, linear.QMAX)
        return int(q.unique().numel())
    return int(linear.weight.detach().unique().numel())
