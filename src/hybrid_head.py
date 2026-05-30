"""Hybrid v1: small backprop classifier head on top of FF-trained features.

Motivation
----------
After 1500 epochs the pure-FF run on modular arithmetic memorised
(train_acc 20×) but never generalised (val_acc ≈ chance). Hypothesis: the
FF features are at least partially informative, but the goodness-sum-argmax
classifier is too rigid to exploit them. A learned linear scorer trained
with backprop and a contrastive loss might pull more out of the same
features. This module is that scorer.

Design
------
- The head sees `[B, n_layers * embed_dim]` features (concatenated per-layer
  rate vectors from `FFEncoder.extract_features`) and produces one scalar
  compatibility score per (context, candidate) input.
- Training: for each batch sample we already have a positive (true c) and a
  negative (random c'). Run features for each, score each, push positive
  score above negative with a contrastive (BCE-on-difference) loss.
- The head is the ONLY component using a global gradient. The FF stack is
  still trained with its own per-layer goodness loss. Features are detached
  before the head sees them so head gradients can't leak back into FF.

Eval
----
For each (a, b, =), score every candidate c' in [0, p) via the head and
take argmax. Same goodness-argmax style as before, just with a learned
scorer instead of `sum_layers goodness`.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.ff_trainer import FFEncoder, build_input_sequence


class CompatibilityHead(nn.Module):
    """Linear scorer over concatenated per-layer FF features.

    A single Linear is intentional: it isolates the question 'do FF features
    contain the relational structure' from any nonlinearity the head adds.
    If a single Linear groks, FF features are good; if not, we'll need
    more capacity (MLP) or, most likely, attention before FF — but that's
    hybrid v2 territory.
    """

    def __init__(self, n_layers: int, embed_dim: int):
        super().__init__()
        self.linear = nn.Linear(n_layers * embed_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features).squeeze(-1)        # [B]


def head_contrastive_loss(score_pos: torch.Tensor,
                          score_neg: torch.Tensor) -> torch.Tensor:
    """Push positive score above negative. -log sigmoid(s_pos - s_neg) per
    sample, mean-reduced. Symmetric to InfoNCE with a single negative."""
    return F.softplus(score_neg - score_pos).mean()


class PredictHead(nn.Module):
    """Direct classifier: features -> logits over vocab_p classes.

    Used by hybrid v3 (exp08) where the head predicts c directly from FF
    features of a MASKED input ([a, b, =, MASK]). The CE loss backpropagates
    INTO the FF stack as an auxiliary shaping signal that pressures FF
    features to encode arithmetic structure. This intentionally breaks the
    pure-FF 'no global gradient' property — we're testing whether a small
    backprop nudge can rescue FF on a relational task.
    """

    def __init__(self, n_layers: int, embed_dim: int, vocab_p: int):
        super().__init__()
        self.linear = nn.Linear(n_layers * embed_dim, vocab_p)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features)        # [B, vocab_p]


@torch.no_grad()
def predict_head_classify(ff_encoder: FFEncoder, head: PredictHead,
                          masked_tokens: torch.Tensor) -> torch.Tensor:
    """Argmax of PredictHead logits on a MASKED [a, b, =, MASK] input."""
    feats = ff_encoder.extract_features(masked_tokens)
    return head(feats).argmax(dim=-1)


@torch.no_grad()
def head_classify(ff_encoder: FFEncoder, head: CompatibilityHead,
                  context_tokens: torch.Tensor, vocab_p: int,
                  chunk: int = 16) -> torch.Tensor:
    """Score every candidate and return argmax. Mirrors FFEncoder.classify
    but uses the learned head instead of summed goodness."""
    B = context_tokens.size(0)
    device = context_tokens.device
    scores = torch.empty(B, vocab_p, device=device)
    for start in range(0, vocab_p, chunk):
        end = min(start + chunk, vocab_p)
        cs = torch.arange(start, end, device=device)
        k = cs.size(0)
        ctx_rep = context_tokens.unsqueeze(1).expand(-1, k, -1)
        cs_rep = cs.unsqueeze(0).expand(B, -1)
        seq = build_input_sequence(
            ctx_rep.reshape(B * k, 3), cs_rep.reshape(B * k)
        )                                                  # [B*k, 4]
        feats = ff_encoder.extract_features(seq)           # [B*k, n_layers*D]
        s = head(feats).reshape(B, k)
        scores[:, start:end] = s
    return scores.argmax(dim=-1)
