"""4-bit FF on MNIST: same architecture as exp04, weights fake-quantized to
int4 with QAT (master fp32 weights, int4 used in forward, STE in backward).

The point of this experiment is the *delta* against exp04 (fp32 baseline).
Run both with the same seed and compare per-epoch val_acc.

Expected outcome (rough): a few points of accuracy loss vs fp32 (FF helps
mitigate it because no long backprop chain to accumulate quant error).
If int4 totally collapses or stays at 10% chance, the QAT setup is broken.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import default
from src.ff_mnist import FFMNISTEncoder
from src.mnist_data import load_mnist
from src.quant import Int4Linear, count_unique_weight_levels
from src.telemetry import CsvLogger, fmt_metrics


@torch.no_grad()
def evaluate(model, loader, device):
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        guess = model.classify(x)
        correct += (guess == y).sum().item()
        total += y.numel()
    return correct / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--ff-lr", type=float, default=3e-3)
    ap.add_argument("--ff-theta", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-root", type=str, default="data/mnist")
    ap.add_argument("--log-dir", type=str, default="runs/exp05_ff_mnist_int4")
    ap.add_argument("--device", type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--log-every", type=int, default=1)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cfg = default()
    cfg.ff.lr = args.ff_lr
    cfg.ff.theta = args.ff_theta

    train_loader, val_loader = load_mnist(args.data_root, args.batch_size)
    model = FFMNISTEncoder(
        cfg.snn, cfg.jepa, cfg.ff,
        input_dim=784, linear_cls=Int4Linear,
    ).to(args.device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params:,} | device: {args.device} | int4 weights | "
          f"theta={args.ff_theta} | ff_lr={args.ff_lr}")

    # confirm at least one Linear is actually quantized
    sample_layer = model.layers[0].proj
    print(f"layer 0 proj is {type(sample_layer).__name__}; "
          f"unique weight levels at init: {count_unique_weight_levels(sample_layer)}")

    logger = CsvLogger(args.log_dir, "train")
    n_layers = cfg.jepa.n_layers

    for epoch in range(args.epochs):
        gap_sum = [0.0] * n_layers
        loss_sum = [0.0] * n_layers
        rate_sum = [0.0] * n_layers
        n_batches = 0
        for x, y in train_loader:
            x, y = x.to(args.device), y.to(args.device)
            metrics = model.train_step(x, y)
            for i in range(n_layers):
                gap_sum[i] += metrics["gap_per_layer"][i]
                loss_sum[i] += metrics["ff_loss_per_layer"][i]
                rate_sum[i] += metrics["rate_per_layer"][i]
            n_batches += 1

        if epoch % args.log_every == 0 or epoch == args.epochs - 1:
            row = {"epoch": epoch}
            for i in range(n_layers):
                row[f"loss_L{i}"] = loss_sum[i] / n_batches
                row[f"gap_L{i}"] = gap_sum[i] / n_batches
                row[f"rate_L{i}"] = rate_sum[i] / n_batches
            row["val_acc"] = evaluate(model, val_loader, args.device)
            logger.log(**row)
            print(fmt_metrics(row))

    # final quant sanity: confirm weights are still on the int4 grid
    levels_per_layer = [
        count_unique_weight_levels(layer.proj) for layer in model.layers
    ]
    print(f"unique weight levels per layer at end: {levels_per_layer}")
    logger.close()


if __name__ == "__main__":
    main()
