"""Hybrid v1: FF-trained encoder + small backprop classifier head.

This script answers a single question that the pure-FF run left open:
are FF features rich enough to grok modular arithmetic, given a smarter
classifier than goodness-sum-argmax? If yes, val_acc will climb past
chance and (hopefully) past the train_acc plateau we saw before. If no,
hybrid v2 (attention before FF) is the next move.

Both fp32 and int4 supported via --quant. Smart spike-rate stop is on by
default. Same SpikeRateMonitor knobs as exp01.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import default
from src.data import make_loaders, vocab_size
from src.ff_trainer import FFEncoder, build_input_sequence
from src.hybrid_head import (CompatibilityHead, head_classify,
                              head_contrastive_loss)
from src.goodness import make_negative_targets
from src.quant import Int4Linear, count_unique_weight_levels
from src.telemetry import CsvLogger, SpikeRateMonitor, fmt_metrics


@torch.no_grad()
def evaluate(ff_encoder: FFEncoder, head: CompatibilityHead,
             loader, p: int, device: str):
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        guess = head_classify(ff_encoder, head, x, vocab_p=p)
        correct += (guess == y).sum().item()
        total += y.numel()
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=97)
    ap.add_argument("--train-frac", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--ff-lr", type=float, default=3e-3)
    ap.add_argument("--ff-theta", type=float, default=2.0)
    ap.add_argument("--head-lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-dir", type=str, default="runs/exp07_hybrid")
    ap.add_argument("--device", type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--embed-dim", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=None)
    ap.add_argument("--quant", type=str, default="none",
                    choices=["none", "int4"])
    ap.add_argument("--v-th", type=float, default=None)
    ap.add_argument("--rate-stop", action="store_true", default=True)
    ap.add_argument("--no-rate-stop", dest="rate_stop", action="store_false")
    ap.add_argument("--rate-min", type=float, default=0.01)
    ap.add_argument("--rate-max", type=float, default=0.5)
    ap.add_argument("--rate-patience", type=int, default=10)
    ap.add_argument("--rate-warmup-epochs", type=int, default=100)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cfg = default()
    cfg.ff.lr = args.ff_lr
    cfg.ff.theta = args.ff_theta
    if args.embed_dim is not None:
        cfg.jepa.embed_dim = args.embed_dim
    if args.n_layers is not None:
        cfg.jepa.n_layers = args.n_layers
    if args.v_th is not None:
        cfg.snn.v_th = args.v_th
    linear_cls = Int4Linear if args.quant == "int4" else nn.Linear

    train_loader, val_loader = make_loaders(
        args.p, args.train_frac, args.batch_size, args.seed
    )

    ff_encoder = FFEncoder(
        vocab_size=vocab_size(args.p),
        snn_cfg=cfg.snn, jepa_cfg=cfg.jepa, ff_cfg=cfg.ff,
        linear_cls=linear_cls,
    ).to(args.device)
    head = CompatibilityHead(
        n_layers=cfg.jepa.n_layers, embed_dim=cfg.jepa.embed_dim,
    ).to(args.device)
    head_opt = torch.optim.Adam(head.parameters(), lr=args.head_lr)

    n_params_ff = sum(p.numel() for p in ff_encoder.parameters())
    n_params_head = sum(p.numel() for p in head.parameters())
    print(f"FF params: {n_params_ff:,} | head params: {n_params_head:,} | "
          f"device: {args.device} | quant={args.quant} | "
          f"embed_dim={cfg.jepa.embed_dim} | n_layers={cfg.jepa.n_layers} | "
          f"v_th={cfg.snn.v_th} | "
          f"train: {len(train_loader.dataset)} | val: {len(val_loader.dataset)}")
    if args.quant == "int4":
        print(f"layer 0 proj: {type(ff_encoder.layers[0].proj).__name__} "
              f"(unique levels init: "
              f"{count_unique_weight_levels(ff_encoder.layers[0].proj)})")

    monitor = SpikeRateMonitor(
        min_rate=args.rate_min, max_rate=args.rate_max,
        patience=args.rate_patience, warmup_epochs=args.rate_warmup_epochs,
    ) if args.rate_stop else None

    logger = CsvLogger(args.log_dir, "train")
    n_layers = cfg.jepa.n_layers

    for epoch in range(args.epochs):
        gap_sum = [0.0] * n_layers
        loss_sum = [0.0] * n_layers
        rate_sum = [0.0] * n_layers
        head_loss_sum = 0.0
        n_batches = 0

        for x, y in train_loader:
            x, y = x.to(args.device), y.to(args.device)

            # FF training (per-layer local loss). Uses the same negative
            # candidates internally.
            metrics = ff_encoder.train_step(x, y, vocab_p=args.p)
            for i in range(n_layers):
                gap_sum[i] += metrics["gap_per_layer"][i]
                loss_sum[i] += metrics["ff_loss_per_layer"][i]
                rate_sum[i] += metrics["rate_per_layer"][i]

            # Head training (global gradient on the head only). Same batch,
            # extract features for positive and negative pairs, detach so
            # no grad flows back into FF.
            neg_y = make_negative_targets(y, args.p)
            pos_in = build_input_sequence(x, y)
            neg_in = build_input_sequence(x, neg_y)
            with torch.no_grad():
                pos_feats = ff_encoder.extract_features(pos_in)
                neg_feats = ff_encoder.extract_features(neg_in)
            score_pos = head(pos_feats)
            score_neg = head(neg_feats)
            head_loss = head_contrastive_loss(score_pos, score_neg)

            head_opt.zero_grad(set_to_none=True)
            head_loss.backward()
            head_opt.step()
            head_loss_sum += head_loss.item()

            n_batches += 1

        if epoch % args.log_every == 0 or epoch == args.epochs - 1:
            row = {"epoch": epoch}
            avg_rates = [rate_sum[i] / n_batches for i in range(n_layers)]
            for i in range(n_layers):
                row[f"loss_L{i}"] = loss_sum[i] / n_batches
                row[f"gap_L{i}"] = gap_sum[i] / n_batches
                row[f"rate_L{i}"] = avg_rates[i]
            row["head_loss"] = head_loss_sum / n_batches
            if epoch % args.eval_every == 0 or epoch == args.epochs - 1:
                row["train_acc"] = evaluate(
                    ff_encoder, head, train_loader, args.p, args.device)
                row["val_acc"] = evaluate(
                    ff_encoder, head, val_loader, args.p, args.device)
            logger.log(**row)
            print(fmt_metrics(row))

            if monitor is not None and epoch >= monitor.warmup_epochs:
                stop, reason = monitor.check(avg_rates, epoch=epoch)
                if stop:
                    print(f"[smart-stop] {reason}")
                    print("[smart-stop] aborting; tune v_th / embed_dim / lr")
                    break

    if args.quant == "int4":
        levels = [
            count_unique_weight_levels(layer.proj)
            for layer in ff_encoder.layers
        ]
        print(f"unique weight levels per layer at end: {levels}")
    logger.close()


if __name__ == "__main__":
    main()
