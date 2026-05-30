"""Hyperparameters for the Frankenstein SNN+JEPA+FF experiment.

Centralised config so every experiment script reads from the same source of
truth. Override individual fields per-experiment via dataclasses.replace.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class DataConfig:
    p: int = 97                    # modulus for a + b mod p
    train_frac: float = 0.5        # fraction of (a,b) pairs in train split
    seed: int = 0


@dataclass
class SNNConfig:
    embed_dim: int = 64            # token embedding dim before LIF
    timesteps: int = 16            # T: spike-train length
    tau_mem: float = 20.0          # LIF membrane time constant (ms)
    tau_syn: float = 5.0           # LIF synaptic time constant (ms)
    v_th: float = 0.3              # firing threshold (low so neurons fire)
    surrogate_beta: float = 10.0   # surrogate-grad sharpness
    embed_init_std: float = 1.5    # token-embedding init std; high enough to drive LIF


@dataclass
class JEPAConfig:
    embed_dim: int = 64            # encoder output dim
    n_layers: int = 3              # encoder depth (also # FF layers)
    hidden_dim: int = 128          # MLP hidden in predictor
    ema_momentum: float = 0.99     # target encoder EMA decay
    vicreg_var_w: float = 1.0      # variance term weight
    vicreg_cov_w: float = 0.04     # covariance term weight


@dataclass
class FFConfig:
    theta: float = 2.0             # goodness threshold
    lr: float = 1e-3
    neg_strategy: Literal["wrong_target", "stale_predictor"] = "wrong_target"


@dataclass
class TrainConfig:
    epochs: int = 5000
    batch_size: int = 512
    lr: float = 1e-3               # used by backprop baselines
    weight_decay: float = 1.0      # heavy WD is the standard grokking trick
    log_every: int = 50
    eval_every: int = 50
    device: str = "cuda"           # "cuda" or "cpu"


@dataclass
class FrankensteinConfig:
    data: DataConfig = field(default_factory=DataConfig)
    snn: SNNConfig = field(default_factory=SNNConfig)
    jepa: JEPAConfig = field(default_factory=JEPAConfig)
    ff: FFConfig = field(default_factory=FFConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def default() -> FrankensteinConfig:
    return FrankensteinConfig()
