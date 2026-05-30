# Spiking · Forward-Forward · JEPA — a backprop-free, quantized learning study

A from-scratch research codebase that asks one question:

> **How far can you get *without* the things modern deep learning takes for granted** —
> without backpropagation, without dense activations, and without full-precision weights?

It stacks three frontier ideas into one "Frankenstein" model and measures each piece against a
clean baseline, with an honest accounting of what worked and what didn't:

- **Spiking neural networks (SNN)** — Leaky-Integrate-and-Fire neurons (via [Norse](https://github.com/norse/norse)),
  so activations are sparse binary *spikes* instead of dense floats.
- **The Forward-Forward algorithm** (Hinton, 2022) — train each layer locally with a
  *goodness* objective, with **no global backward pass**.
- **JEPA** (Joint-Embedding Predictive Architecture) — a self-supervised, predict-in-latent-space
  objective with VICReg-style anti-collapse regularization and an EMA target encoder.
- **4-bit quantization-aware training (int4 QAT)** — a custom straight-through-estimator
  `Int4Linear` dropped into the Forward-Forward stack to test how brain-like local learning
  holds up under aggressive quantization.

Everything is implemented in plain PyTorch. **[`RESULTS.md`](RESULTS.md) is the lab notebook** —
per-stage headline numbers, healthy-vs-broken diagnostic ranges, and a chronological log of the
seven real bugs that cost the most time to find.

---

## Headline results

| Experiment | Setup | Result |
|---|---|---|
| **Transformer baseline** | modular arithmetic, heavy weight decay | **groks**: val-acc 0.57 → **0.9998** between epochs 100–150 |
| **SNN front-end** | token → LIF spike-train encoder | healthy spike rates **24–35%** per layer (non-degenerate) |
| **JEPA core (backprop)** | predict-in-latent + VICReg + EMA | 1% → **70 / 61%** train/val in 200 epochs; no representation collapse |
| **Forward-Forward on MNIST** | 3 LIF layers, local goodness, **no backprop** | **~92%** val-acc — backprop-free and spiking |
| **FF on MNIST, int4 weights** | same model, 4-bit QAT | within **1–2 accuracy points** of the fp32 baseline |
| **FF on modular arithmetic** | the hard relational task | **honest negative**: memorizes (20× chance train) but **never groks** — vs the Transformer's 99.98% |

**The negative result is the point of the study.** Forward-Forward's per-layer *goodness* signal
learns real per-layer discrimination on a relational task, but its local objective can't reproduce
the cross-position mixing that lets a Transformer grok — and that gap is measured, not hand-waved.
Quantization cost also scales with task difficulty: ~1–2 points on MNIST (strong signal), but
~30% of the goodness margin on the hard task (weak signal + quant noise compound).

---

## Why this is interesting

- **No backprop.** Forward-Forward trains each layer with its own local optimizer on a
  positive/negative goodness contrast — no end-to-end gradient chain. That pairs *naturally* with
  4-bit weights, because there's no long backward path to accumulate quantization error; each
  layer compensates locally for its own quant noise.
- **Sparse + spiking.** LIF neurons fire on a small fraction of timesteps, the kind of event-driven
  sparsity neuromorphic hardware exploits.
- **Reproducible & falsifiable.** Every claim in the table has a script in `experiments/` and a
  logged `runs/*/train.csv`. The repo also ships the *diagnostic ranges* (healthy spike rates,
  expected goodness gaps) so a run that drifts can be triaged fast.

---

## Repository layout

| Path | What it is |
|---|---|
| `src/config.py` | One dataclass tree of every hyperparameter (SNN / JEPA / FF / train) |
| `src/encoding.py`, `src/snn_frontend.py` | Token → LIF spike-train encoder + spiking layers |
| `src/ff_trainer.py`, `src/goodness.py` | The Forward-Forward mechanic: per-layer goodness, local updates |
| `src/jepa_core.py` | JEPA predictor + EMA target encoder + VICReg loss |
| `src/quant.py` | `Int4Linear` — symmetric per-channel int4 QAT with a straight-through estimator |
| `src/telemetry.py` | Spike-rate monitor + smart-stop guard for long runs |
| `experiments/exp0*.py` | One runnable script per row of the results table |
| `runs/*/train.csv` | Logged training curves backing every number above |
| [`RESULTS.md`](RESULTS.md) | Full lab notebook: per-stage diagnostics + the bug log |

## Run it

```bash
pip install -r requirements.txt        # torch, norse, numpy, einops, tqdm

python experiments/exp02_transformer_baseline.py   # sanity: modular-arithmetic grokking
python experiments/exp04_ff_mnist.py               # Forward-Forward on MNIST (~92%)
python experiments/exp05_ff_mnist_int4.py          # the int4 QAT variant
```

MNIST downloads to `data/` on first run (git-ignored). A CUDA GPU is recommended;
set `device="cpu"` in `src/config.py` to run on CPU.

## License

MIT — see [LICENSE](LICENSE).
