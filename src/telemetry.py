"""Lightweight CSV + console telemetry.

We deliberately keep the format dumb so the notebook can pandas.read_csv it
without dragging in tensorboard / wandb. One row per logged step.
"""
from __future__ import annotations

import csv
import os
import time
from pathlib import Path
from typing import Any


class CsvLogger:
    def __init__(self, log_dir: str | os.PathLike, name: str = "log"):
        self.dir = Path(log_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{name}.csv"
        self._writer = None
        self._fp = None
        self._fields: list[str] | None = None
        self._t0 = time.time()

    def log(self, **fields: Any) -> None:
        fields = {"wall_s": round(time.time() - self._t0, 3), **fields}
        if self._writer is None:
            self._fields = list(fields.keys())
            self._fp = open(self.path, "w", newline="")
            self._writer = csv.DictWriter(self._fp, fieldnames=self._fields)
            self._writer.writeheader()
        else:
            for k in fields:
                if k not in self._fields:
                    raise ValueError(
                        f"new field {k!r} not in initial schema {self._fields}"
                    )
        self._writer.writerow(fields)
        self._fp.flush()

    def close(self) -> None:
        if self._fp is not None:
            self._fp.close()


def fmt_metrics(metrics: dict) -> str:
    """Pretty one-line printer."""
    parts = []
    for k, v in metrics.items():
        if isinstance(v, float):
            parts.append(f"{k}={v:.4f}")
        else:
            parts.append(f"{k}={v}")
    return " | ".join(parts)


class SpikeRateMonitor:
    """Smart-stop guard for SNN training. Aborts if any layer's mean spike
    rate stays outside [min_rate, max_rate] for `patience` consecutive checks.

    The healthy band on this project is roughly 5-15% (rates below ~2% mean
    neurons are dying and FF can't discriminate; rates above ~50% mean
    saturation, often from a residual or stacking bug). The default min is
    set lower than the band's lower edge so transient dips don't trip the
    stop — only a sustained collapse will.

    Use:
        mon = SpikeRateMonitor(min_rate=0.02, max_rate=0.5,
                               patience=10, warmup_epochs=100)
        ...
        if epoch >= mon.warmup_epochs:
            stop, reason = mon.check(rates_per_layer, epoch)
            if stop:
                print(f"[smart-stop] {reason}")
                break
    """

    def __init__(self, min_rate: float = 0.02, max_rate: float = 0.5,
                 patience: int = 10, warmup_epochs: int = 100):
        self.min_rate = min_rate
        self.max_rate = max_rate
        self.patience = patience
        self.warmup_epochs = warmup_epochs
        self.bad_streak: list[int] = []

    def check(self, rates: list[float], epoch: int = -1):
        """Returns (should_stop: bool, reason: str | None)."""
        if not self.bad_streak:
            self.bad_streak = [0] * len(rates)
        for i, r in enumerate(rates):
            if r < self.min_rate or r > self.max_rate:
                self.bad_streak[i] += 1
                if self.bad_streak[i] >= self.patience:
                    side = "below floor" if r < self.min_rate else "above ceiling"
                    return True, (
                        f"layer {i} spike rate {r:.4f} {side} "
                        f"[{self.min_rate:.3f}, {self.max_rate:.3f}] "
                        f"for {self.patience} consecutive checks "
                        f"(epoch {epoch})"
                    )
            else:
                self.bad_streak[i] = 0
        return False, None
