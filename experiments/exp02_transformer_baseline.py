"""Sanity baseline: tiny decoder-only Transformer on modular arithmetic.

The point of this script is *not* to be novel; it's to reproduce the
canonical grokking curve (Power et al. 2022) so that we trust the dataset,
the splits, and the eval loop before we plug in any of the brain-inspired
weirdness from the rest of the project.

Expected behavior with default hyperparameters (p=97, train_frac=0.5,
weight_decay=1.0, AdamW, ~5k epochs): train accuracy hits ~100% within a
few hundred steps, then validation accuracy stays near chance for a long
plateau before sharply rising past 90%. That delayed climb is grokking.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# allow running as `python experiments/exp02_...` from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config as cfg
from src.data import make_loaders, vocab_size
from src.telemetry import CsvLogger, fmt_metrics


class TinyTransformer(nn.Module):
    def __init__(self, vocab: int, d_model: int = 128, n_heads: int = 4,
                 n_layers: int = 2, seq_len: int = 3):
        super().__init__()
        self.tok_embed = nn.Embedding(vocab, d_model)
        self.pos_embed = nn.Embedding(seq_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=4 * d_model,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)
        self.register_buffer("pos_ids", torch.arange(seq_len).unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 3]
        h = self.tok_embed(x) + self.pos_embed(self.pos_ids)
        h = self.encoder(h)
        h = self.norm(h[:, -1])           # read out the "=" position
        return self.head(h)               # logits over vocab


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y, reduction="sum")
        loss_sum += loss.item()
        correct += (logits.argmax(-1) == y).sum().item()
        total += y.numel()
    return correct / total, loss_sum / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=97)
    ap.add_argument("--train-frac", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1.0)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-dir", type=str, default="runs/exp02_transformer")
    ap.add_argument("--device", type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()

    torch.manual_seed(args.seed)

    train_loader, val_loader = make_loaders(
        args.p, args.train_frac, args.batch_size, args.seed
    )
    model = TinyTransformer(
        vocab=vocab_size(args.p),
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        seq_len=3,
    ).to(args.device)

    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
        betas=(0.9, 0.98),
    )

    logger = CsvLogger(args.log_dir, "train")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params:,} | device: {args.device} | "
          f"train: {len(train_loader.dataset)} | val: {len(val_loader.dataset)}")

    step = 0
    for epoch in range(args.epochs):
        model.train()
        train_correct = train_total = 0
        train_loss_sum = 0.0
        for x, y in train_loader:
            x, y = x.to(args.device), y.to(args.device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            train_loss_sum += loss.item() * y.numel()
            train_correct += (logits.argmax(-1) == y).sum().item()
            train_total += y.numel()
            step += 1

        if epoch % args.log_every == 0 or epoch == args.epochs - 1:
            train_acc = train_correct / train_total
            train_loss = train_loss_sum / train_total
            val_acc, val_loss = evaluate(model, val_loader, args.device)
            metrics = dict(
                epoch=epoch, step=step,
                train_loss=train_loss, train_acc=train_acc,
                val_loss=val_loss, val_acc=val_acc,
            )
            logger.log(**metrics)
            print(fmt_metrics(metrics))

    logger.close()


if __name__ == "__main__":
    main()
