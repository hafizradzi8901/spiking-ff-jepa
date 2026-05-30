"""FF + SNN on MNIST: validate that the FF trainer actually works on a task
where FF is known to succeed.

Setup follows Hinton 2022: the label is embedded as a one-hot in the first
10 pixels of each (flattened) image. Positive pass uses the true label;
negative pass uses a random wrong label. Each FF layer is an LIF unit
trained with its own Adam optimizer; rate vectors are L2-normalised before
flowing to the next layer; goodness is sum-of-squared rates.

Eval: for each test image, compute total-across-layers goodness for every
candidate label; predict argmax.

Expected: per-layer goodness gap visibly opens within a few epochs and val
accuracy climbs well above the 10% chance baseline.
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
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--ff-lr", type=float, default=3e-3)
    ap.add_argument("--ff-theta", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-root", type=str, default="data/mnist")
    ap.add_argument("--log-dir", type=str, default="runs/exp04_ff_mnist")
    ap.add_argument("--device", type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--log-every", type=int, default=1)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    cfg = default()
    cfg.ff.lr = args.ff_lr
    cfg.ff.theta = args.ff_theta

    train_loader, val_loader = load_mnist(args.data_root, args.batch_size)
    model = FFMNISTEncoder(cfg.snn, cfg.jepa, cfg.ff, input_dim=784).to(args.device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params:,} | device: {args.device} | "
          f"theta={args.ff_theta} | ff_lr={args.ff_lr}")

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

    logger.close()


if __name__ == "__main__":
    main()
