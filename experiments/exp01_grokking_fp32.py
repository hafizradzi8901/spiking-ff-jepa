"""Stage-4 the Frankenstein: SNN front-end + JEPA-style joint embedding +
Forward-Forward layer-wise training, fp32, on modular arithmetic.

This is the headline experiment. It answers: can an SNN trained without any
global gradient signal (FF only, per-layer local updates) learn (a + b) mod p,
and if so, does it grok the way a Transformer does?

Telemetry per epoch:
  - per-layer FF loss
  - per-layer goodness gap (positive - negative)
  - per-layer mean spike rate
  - train and val accuracy via goodness-argmax classification

If you see val_acc rise sharply *after* train_acc has plateaued near 1.0,
that's the grokking signature carried over from the Transformer baseline.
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
from src.ff_trainer import FFEncoder
from src.quant import Int4Linear, count_unique_weight_levels
from src.telemetry import CsvLogger, SpikeRateMonitor, fmt_metrics


@torch.no_grad()
def evaluate(model: FFEncoder, loader, p: int, device: str):
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        guess = model.classify(x, vocab_p=p)
        correct += (guess == y).sum().item()
        total += y.numel()
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=97)
    ap.add_argument("--train-frac", type=float, default=0.5)
    ap.add_argument("--epochs", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--ff-lr", type=float, default=1e-3)
    ap.add_argument("--ff-theta", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-dir", type=str, default="runs/exp01_frankenstein")
    ap.add_argument("--device", type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--embed-dim", type=int, default=None,
                    help="override jepa.embed_dim (hidden width). default 64.")
    ap.add_argument("--n-layers", type=int, default=None,
                    help="override jepa.n_layers (FF stack depth). default 3.")
    ap.add_argument("--quant", type=str, default="none",
                    choices=["none", "int4"],
                    help="weight quantization: 'none' (fp32) or 'int4'.")
    ap.add_argument("--v-th", type=float, default=None,
                    help="override LIF firing threshold. config default 0.3, "
                         "but 0.15 typically needed for embed_dim>=128 to keep "
                         "spike rates in 5-15% band.")
    ap.add_argument("--rate-stop", action="store_true", default=True,
                    help="abort if spike rates collapse outside healthy band")
    ap.add_argument("--no-rate-stop", dest="rate_stop", action="store_false")
    ap.add_argument("--rate-min", type=float, default=0.01,
                    help="floor below which sustained rates count as collapse. "
                         "set just below the slowest healthy config we've seen.")
    ap.add_argument("--rate-max", type=float, default=0.5)
    ap.add_argument("--rate-patience", type=int, default=10,
                    help="consecutive bad checks before aborting")
    ap.add_argument("--rate-warmup-epochs", type=int, default=100,
                    help="don't check rates until this epoch (let init settle)")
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
    model = FFEncoder(
        vocab_size=vocab_size(args.p),
        snn_cfg=cfg.snn, jepa_cfg=cfg.jepa, ff_cfg=cfg.ff,
        linear_cls=linear_cls,
    ).to(args.device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params:,} | device: {args.device} | quant={args.quant} | "
          f"embed_dim={cfg.jepa.embed_dim} | n_layers={cfg.jepa.n_layers} | "
          f"v_th={cfg.snn.v_th} | "
          f"train: {len(train_loader.dataset)} | val: {len(val_loader.dataset)} | "
          f"theta={args.ff_theta} | ff_lr={args.ff_lr}")
    monitor = SpikeRateMonitor(
        min_rate=args.rate_min, max_rate=args.rate_max,
        patience=args.rate_patience, warmup_epochs=args.rate_warmup_epochs,
    ) if args.rate_stop else None
    if args.quant == "int4":
        print(f"layer 0 proj: {type(model.layers[0].proj).__name__} "
              f"(unique levels init: {count_unique_weight_levels(model.layers[0].proj)})")

    logger = CsvLogger(args.log_dir, "train")

    for epoch in range(args.epochs):
        # accumulate per-layer stats across batches
        n_layers = cfg.jepa.n_layers
        gap_sum = [0.0] * n_layers
        loss_sum = [0.0] * n_layers
        rate_sum = [0.0] * n_layers
        n_batches = 0

        for x, y in train_loader:
            x, y = x.to(args.device), y.to(args.device)
            metrics = model.train_step(x, y, vocab_p=args.p)
            for i in range(n_layers):
                gap_sum[i] += metrics["gap_per_layer"][i]
                loss_sum[i] += metrics["ff_loss_per_layer"][i]
                rate_sum[i] += metrics["rate_per_layer"][i]
            n_batches += 1

        if epoch % args.log_every == 0 or epoch == args.epochs - 1:
            row = {"epoch": epoch}
            avg_rates = [rate_sum[i] / n_batches for i in range(n_layers)]
            for i in range(n_layers):
                row[f"loss_L{i}"] = loss_sum[i] / n_batches
                row[f"gap_L{i}"] = gap_sum[i] / n_batches
                row[f"rate_L{i}"] = avg_rates[i]
            if epoch % args.eval_every == 0 or epoch == args.epochs - 1:
                row["train_acc"] = evaluate(model, train_loader, args.p, args.device)
                row["val_acc"] = evaluate(model, val_loader, args.p, args.device)
            logger.log(**row)
            print(fmt_metrics(row))

            if monitor is not None and epoch >= monitor.warmup_epochs:
                stop, reason = monitor.check(avg_rates, epoch=epoch)
                if stop:
                    print(f"[smart-stop] {reason}")
                    print("[smart-stop] aborting run; tune v_th, embed_dim, "
                          "or ff_lr and try again. healthy band is 5-15% "
                          "spike rate per layer.")
                    break

    if args.quant == "int4":
        levels = [count_unique_weight_levels(layer.proj) for layer in model.layers]
        print(f"unique weight levels per layer at end: {levels}")
    logger.close()


if __name__ == "__main__":
    main()
