"""Forward-Forward layer-wise trainer for the SNN+JEPA Frankenstein.

Each SNN layer in the encoder has its own optimizer and per-layer loss.
There is no global backward pass. The forward computation is done once per
sample (positive and negative), and after each layer we:
  1. Compute the layer's goodness on positive and negative inputs.
  2. Compute the local FF loss.
  3. Take a gradient step on this layer's parameters only.
  4. **Detach** the spike-train output before passing it to the next layer
     so no gradient flows backward.

This is the core promise of FF: no global activation buffer, layers learn
independently. Memory-wise, only one layer's gradients are alive at a time.

Eval is a goodness-based classifier: for each test (a, b, =), run the
encoder on [a, b, =, c'] for every c' in 0..p-1, sum the goodness across
layers, and predict argmax.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
import torch.nn as nn

from norse.torch.functional.lif import LIFParameters
from norse.torch.module.lif import LIFCell

from src.config import FFConfig, JEPAConfig, SNNConfig
from src.encoding import TokenSpikeEncoder
from src.goodness import ff_layer_loss, make_negative_targets

SEQ_LEN = 4  # context [a, b, =] + candidate c'  (length-4 input sequence)


def l2_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """L2-normalize the last dim, then scale by sqrt(D) so per-dim magnitudes
    stay ~unit (LayerNorm-style). The standard Hinton FF trick destroys
    magnitude information across the whole vector while keeping each dim's
    scale stable enough that downstream LIF neurons can actually fire."""
    D = x.shape[-1]
    return x / (x.norm(dim=-1, keepdim=True) + eps) * (D ** 0.5)


class FFLIFLayer(nn.Module):
    """One FF unit: Linear projection driving an LIF over T timesteps,
    output is the time-averaged spike rate.

    Input:  rate vector [B, dim_in]   (continuous, in [0, 1] approximately)
    Output: rate vector [B, dim_out]  (continuous, in [0, 1])

    Goodness for FF is computed on the *output rate* before normalization.
    The next layer receives the L2-normalized rate.
    """

    def __init__(self, dim_in: int, dim_out: int, snn_cfg: SNNConfig,
                 linear_cls=nn.Linear):
        super().__init__()
        self.cfg = snn_cfg
        self.proj = linear_cls(dim_in, dim_out)
        self.lif = LIFCell(
            p=LIFParameters(
                tau_mem_inv=torch.as_tensor(1000.0 / snn_cfg.tau_mem),
                tau_syn_inv=torch.as_tensor(1000.0 / snn_cfg.tau_syn),
                v_th=torch.as_tensor(snn_cfg.v_th),
                alpha=torch.as_tensor(snn_cfg.surrogate_beta),
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        current = self.proj(x)                       # [B, dim_out]
        state = None
        rate = torch.zeros_like(current)
        for _ in range(self.cfg.timesteps):
            z, state = self.lif(current, state)
            rate = rate + z
        return rate / self.cfg.timesteps


def goodness_from_rate(rate: torch.Tensor) -> torch.Tensor:
    """Hinton FF goodness = sum of squared activations. rate: [B, D] -> [B].
    Scales with hidden dim, so theta should be set in proportion to D."""
    return rate.pow(2).sum(dim=-1)


def build_input_sequence(context_tokens: torch.Tensor,
                         candidate: torch.Tensor) -> torch.Tensor:
    """Concatenate [a, b, =] context with a candidate target token.

    context_tokens: [B, 3]   candidate: [B] -> [B, 4]
    """
    return torch.cat([context_tokens, candidate.unsqueeze(1)], dim=1)


class FFEncoder(nn.Module):
    """SNN front-end + per-layer FF-trained stack.

    Pipeline:
      tokens [B, 4] -> tok_encoder -> spike train [T, B, 4, D]
                    -> time-pool to rate [B, 4, D] -> flatten [B, 4*D]
                    -> L2 normalize
                    -> FF layer 0 (rate -> rate) -> goodness, normalize
                    -> FF layer 1 -> goodness, normalize
                    -> ... etc.

    Each FF layer has its own optimizer. tok_encoder is co-trained with layer 0.
    Inter-layer communication is via L2-normalised rate vectors so layers
    cannot cheat off raw magnitude.
    """

    def __init__(self, vocab_size: int,
                 snn_cfg: SNNConfig, jepa_cfg: JEPAConfig, ff_cfg: FFConfig,
                 linear_cls=nn.Linear):
        super().__init__()
        self.snn_cfg = snn_cfg
        self.jepa_cfg = jepa_cfg
        self.ff_cfg = ff_cfg

        self.tok_encoder = TokenSpikeEncoder(vocab_size, snn_cfg)
        first_in = SEQ_LEN * snn_cfg.embed_dim
        dims = [first_in] + [jepa_cfg.embed_dim] * jepa_cfg.n_layers
        self.layers = nn.ModuleList([
            FFLIFLayer(dims[i], dims[i + 1], snn_cfg, linear_cls=linear_cls)
            for i in range(len(dims) - 1)
        ])

        self.layer_opts: List[torch.optim.Optimizer] = []
        first = True
        for layer in self.layers:
            params = list(layer.parameters())
            if first:
                params = params + list(self.tok_encoder.parameters())
                first = False
            self.layer_opts.append(torch.optim.Adam(params, lr=ff_cfg.lr))

    def _input_rate(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens [B, S] -> [B, S*D] flattened, time-pooled, L2-normalized."""
        spikes = self.tok_encoder(tokens)             # [T, B, S, D]
        rate = spikes.mean(dim=0)                     # [B, S, D]
        B = rate.shape[0]
        return l2_normalize(rate.reshape(B, -1))      # [B, S*D]

    def train_step(self, context_tokens: torch.Tensor,
                   true_targets: torch.Tensor, vocab_p: int):
        """One FF training step on a batch."""
        neg_targets = make_negative_targets(true_targets, vocab_p)
        pos_in = build_input_sequence(context_tokens, true_targets)
        neg_in = build_input_sequence(context_tokens, neg_targets)

        pos = self._input_rate(pos_in)                # [B, 4*D]
        neg = self._input_rate(neg_in)

        per_layer_losses, per_layer_gaps, per_layer_rates = [], [], []
        for i, layer in enumerate(self.layers):
            pos_out = layer(pos)
            neg_out = layer(neg)

            g_pos = goodness_from_rate(pos_out)
            g_neg = goodness_from_rate(neg_out)
            loss, gap = ff_layer_loss(g_pos, g_neg, self.ff_cfg.theta)

            self.layer_opts[i].zero_grad(set_to_none=True)
            loss.backward()
            self.layer_opts[i].step()

            per_layer_losses.append(loss.item())
            per_layer_gaps.append(gap.item())
            per_layer_rates.append(pos_out.detach().mean().item())

            # detach + L2 normalize before passing to next layer
            pos = l2_normalize(pos_out.detach())
            neg = l2_normalize(neg_out.detach())

        return {
            "ff_loss_per_layer": per_layer_losses,
            "gap_per_layer": per_layer_gaps,
            "rate_per_layer": per_layer_rates,
        }

    @torch.no_grad()
    def total_goodness(self, tokens: torch.Tensor) -> torch.Tensor:
        """Sum goodness across all FF layers (skipping the input rate)."""
        x = self._input_rate(tokens)
        total = torch.zeros(tokens.size(0), device=tokens.device)
        for layer in self.layers:
            x_out = layer(x)
            total = total + goodness_from_rate(x_out)
            x = l2_normalize(x_out)
        return total

    def extract_features(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return concatenated per-layer rate vectors [B, n_layers * embed_dim].

        Used by the hybrid head for backprop classification on top of
        FF-trained features. Caller decides whether to detach (typical: yes,
        so head training doesn't backprop into the FF stack)."""
        x = self._input_rate(tokens)
        feats = []
        for layer in self.layers:
            x_out = layer(x)
            feats.append(x_out)
            x = l2_normalize(x_out)
        return torch.cat(feats, dim=-1)

    @torch.no_grad()
    def classify(self, context_tokens: torch.Tensor, vocab_p: int,
                 chunk: int = 16) -> torch.Tensor:
        """For each context, evaluate goodness over every candidate c in
        0..vocab_p-1 and return the argmax.

        We chunk over candidates to keep memory bounded for large p.
        """
        B = context_tokens.size(0)
        device = context_tokens.device
        scores = torch.empty(B, vocab_p, device=device)
        for start in range(0, vocab_p, chunk):
            end = min(start + chunk, vocab_p)
            cs = torch.arange(start, end, device=device)             # [k]
            k = cs.size(0)
            ctx_rep = context_tokens.unsqueeze(1).expand(-1, k, -1)   # [B, k, 3]
            cs_rep = cs.unsqueeze(0).expand(B, -1)                    # [B, k]
            seq = build_input_sequence(
                ctx_rep.reshape(B * k, 3), cs_rep.reshape(B * k)
            )                                                          # [B*k, 4]
            g = self.total_goodness(seq).reshape(B, k)                 # [B, k]
            scores[:, start:end] = g
        return scores.argmax(dim=-1)
