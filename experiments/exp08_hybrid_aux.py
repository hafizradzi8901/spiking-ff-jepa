"""Hybrid v3: FF training + auxiliary 'predict c' backprop into FF.

What this tests
---------------
Hybrid v1 showed FF features memorize but don't generalize even with a
learned head. Diagnosis: features themselves lack relational structure.
This experiment gives FF features a shaping signal: a PredictHead is
trained with cross-entropy on a MASKED input [a, b, =, MASK] -> c, and
its gradient backpropagates INTO the FF stack via a separate global
optimizer. FF's per-layer goodness loss still runs (so FF retains its
local rule), but it now has company.

This DELIBERATELY breaks the "pure FF, no global gradient" property. The
question is whether a small backprop nudge can rescue FF + SNN on a
relational task. If val_acc climbs past ~30%, the hybrid is working; if
it stays near chance, even gradient shaping can't fix it and the SNN+FF
combo simply doesn't have the right inductive bias for modular arithmetic.

Two optimizers on FF params
---------------------------
- self.layer_opts in FFEncoder run per-layer FF loss (existing).
- aux_opt is a SECOND Adam over (FF params + PredictHead params) that
  applies the auxiliary CE gradient. This is unusual (two Adams tracking
  the same params have separate momentum state), but it cleanly separates
  the two training signals so we can ablate either by zeroing its lr.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import default
from src.data import make_loaders, mask_candidate, vocab_size
from src.ff_trainer import FFEncoder, build_input_sequence
from src.hybrid_head import PredictHead, predict_head_classify
from src.quant import Int4Linear, count_unique_weight_levels
from src.telemetry import CsvLogger, SpikeRateMonitor, fmt_metrics


@torch.no_grad()
def evaluate(ff_encoder: FFEncoder, head: PredictHead,
             loader, p: int, device: str):
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        masked = mask_candidate(x, p)
        guess = predict_head_classify(ff_encoder, head, masked)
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
    ap.add_argument("--aux-lr", type=float, default=1e-3,
                    help="lr for the auxiliary CE optimizer (over FF + head).")
    ap.add_argument("--aux-weight", type=float, default=1.0,
                    help="multiplier on aux CE loss before backward.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-dir", type=str, default="runs/exp08_hybrid_aux")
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
    head = PredictHead(
        n_layers=cfg.jepa.n_layers,
        embed_dim=cfg.jepa.embed_dim,
        vocab_p=args.p,
    ).to(args.device)
    aux_opt = torch.optim.Adam(
        list(ff_encoder.parameters()) + list(head.parameters()),
        lr=args.aux_lr,
    )

    n_params_ff = sum(p.numel() for p in ff_encoder.parameters())
    n_params_head = sum(p.numel() for p in head.parameters())
    print(f"FF params: {n_params_ff:,} | head params: {n_params_head:,} | "
          f"device: {args.device} | quant={args.quant} | "
          f"embed_dim={cfg.jepa.embed_dim} | n_layers={cfg.jepa.n_layers} | "
          f"v_th={cfg.snn.v_th} | ff_lr={args.ff_lr} | aux_lr={args.aux_lr} | "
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
        aux_loss_sum = 0.0
        n_batches = 0

        for x, y in train_loader:
            x, y = x.to(args.device), y.to(args.device)

            # Path 1: FF training (per-layer local goodness loss, unchanged).
            metrics = ff_encoder.train_step(x, y, vocab_p=args.p)
            for i in range(n_layers):
                gap_sum[i] += metrics["gap_per_layer"][i]
                loss_sum[i] += metrics["ff_loss_per_layer"][i]
                rate_sum[i] += metrics["rate_per_layer"][i]

            # Path 2: Auxiliary prediction (CE loss with gradient INTO FF).
            # Build [a, b, =, MASK] from the same batch; ask head to recover c.
            masked = mask_candidate(x, args.p)
            features = ff_encoder.extract_features(masked)     # grad enabled
            logits = head(features)                             # [B, vocab_p]
            aux_loss = args.aux_weight * F.cross_entropy(logits, y)

            aux_opt.zero_grad(set_to_none=True)
            aux_loss.backward()
            aux_opt.step()
            aux_loss_sum += aux_loss.item()

            n_batches += 1

        if epoch % args.log_every == 0 or epoch == args.epochs - 1:
            row = {"epoch": epoch}
            avg_rates = [rate_sum[i] / n_batches for i in range(n_layers)]
            for i in range(n_layers):
                row[f"loss_L{i}"] = loss_sum[i] / n_batches
                row[f"gap_L{i}"] = gap_sum[i] / n_batches
                row[f"rate_L{i}"] = avg_rates[i]
            row["aux_loss"] = aux_loss_sum / n_batches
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
