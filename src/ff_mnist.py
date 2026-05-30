"""FF encoder for MNIST: stacked FFLIFLayers trained per-layer.

Same FF mechanics as ff_trainer.FFEncoder (per-layer Adam, L2-normalisation
between layers, sum-of-squares goodness on output rates), but the input
pipeline is image pixels rather than tokens.

We feed the (label-embedded, flattened) image directly into FF layer 0 as
its rate vector. No separate spike-encoding front end — the image pixel
intensities are already in [0, 1] and serve as initial rates. (We tried a
Poisson encoder; it adds noise without measurably helping at this scale.)
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

from src.config import FFConfig, JEPAConfig, SNNConfig
from src.ff_trainer import FFLIFLayer, goodness_from_rate, l2_normalize
from src.goodness import ff_layer_loss
from src.mnist_data import embed_label, make_negative_labels


class FFMNISTEncoder(nn.Module):
    """Pixel input -> stack of FFLIFLayers with per-layer Adam optimizers."""

    def __init__(self, snn_cfg: SNNConfig, jepa_cfg: JEPAConfig,
                 ff_cfg: FFConfig, input_dim: int = 784,
                 linear_cls=nn.Linear):
        super().__init__()
        self.snn_cfg = snn_cfg
        self.ff_cfg = ff_cfg
        dims = [input_dim] + [jepa_cfg.embed_dim] * jepa_cfg.n_layers
        self.layers = nn.ModuleList([
            FFLIFLayer(dims[i], dims[i + 1], snn_cfg, linear_cls=linear_cls)
            for i in range(len(dims) - 1)
        ])
        self.layer_opts: List[torch.optim.Optimizer] = [
            torch.optim.Adam(layer.parameters(), lr=ff_cfg.lr)
            for layer in self.layers
        ]

    def train_step(self, images: torch.Tensor, labels: torch.Tensor,
                   n_classes: int = 10):
        neg_labels = make_negative_labels(labels, n_classes)
        pos = l2_normalize(embed_label(images, labels, n_classes))
        neg = l2_normalize(embed_label(images, neg_labels, n_classes))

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

            pos = l2_normalize(pos_out.detach())
            neg = l2_normalize(neg_out.detach())

        return {
            "ff_loss_per_layer": per_layer_losses,
            "gap_per_layer": per_layer_gaps,
            "rate_per_layer": per_layer_rates,
        }

    @torch.no_grad()
    def total_goodness(self, images: torch.Tensor, labels: torch.Tensor,
                       n_classes: int = 10) -> torch.Tensor:
        x = l2_normalize(embed_label(images, labels, n_classes))
        total = torch.zeros(images.size(0), device=images.device)
        for layer in self.layers:
            x_out = layer(x)
            total = total + goodness_from_rate(x_out)
            x = l2_normalize(x_out)
        return total

    @torch.no_grad()
    def classify(self, images: torch.Tensor, n_classes: int = 10) -> torch.Tensor:
        """Score each candidate label by total goodness; return argmax."""
        B = images.size(0)
        device = images.device
        scores = torch.empty(B, n_classes, device=device)
        for c in range(n_classes):
            cand = torch.full((B,), c, device=device, dtype=torch.long)
            scores[:, c] = self.total_goodness(images, cand, n_classes)
        return scores.argmax(dim=-1)
