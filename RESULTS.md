# Ablation results & diagnostic baselines

This is a single source of truth for what we built, what numbers each
stage produced, and what to look at first when something breaks. Update
it whenever a stage's behaviour changes.

Last updated: 2026-05-12.

---

## Stage matrix

| # | Stage | Script | Status | Headline result |
|---|---|---|---|---|
| 1 | Modular-arithmetic dataset | [src/data.py](src/data.py) | working | 9409 (a,b) pairs at p=97; clean train/val split |
| 2 | Transformer baseline (sanity) | [experiments/exp02_transformer_baseline.py](experiments/exp02_transformer_baseline.py) | **groks** | val_acc 0.57 → 0.997 between epoch 100–150 |
| 3 | SNN front-end (Norse LIF) | [src/encoding.py](src/encoding.py), [src/snn_frontend.py](src/snn_frontend.py) | working | spike rate 24–35% per layer at default config |
| 4 | JEPA core + backprop | [experiments/exp03_jepa_backprop.py](experiments/exp03_jepa_backprop.py) | learning | 1% → 70/61% train/val acc in 200 epochs |
| 5 | FF trainer on MNIST | [experiments/exp04_ff_mnist.py](experiments/exp04_ff_mnist.py) | **working** | 90% val acc by epoch 10, plateaus ~92% with current width |
| 6 | FF trainer on modular arithmetic | [experiments/exp01_grokking_fp32.py](experiments/exp01_grokking_fp32.py) | learning slowly | gap clearly opens, val_acc ~7% at epoch 200 — full grok untried |
| 7 | FF trainer on MNIST with **int4 weights** | [experiments/exp05_ff_mnist_int4.py](experiments/exp05_ff_mnist_int4.py) | **working** | within 1–2 acc points of fp32 baseline at matched epochs |
| 8 | FF on modular arithmetic, fp32 vs int4 long run (1500 epochs, embed_dim=128) | [experiments/exp01_grokking_fp32.py](experiments/exp01_grokking_fp32.py) | **memorizes, does not grok** | fp32 train_acc 20% / val_acc 0.7%; int4 9% / 0.6%. Both plateaued ~epoch 1200. |

---

## Per-stage details (with diagnostic ranges)

### Transformer baseline — `exp02_transformer_baseline.py`

What it tests: dataset + eval loop are sound; modular-arithmetic grokking is real on this hardware.

**Healthy run** (default args, RTX-class GPU, ~10 min):
```
epoch=50    train_acc=1.0   val_acc=0.48    ← memorisation done, plateau begins
epoch=100   train_acc=1.0   val_acc=0.57    ← long flat (this is normal)
epoch=150   train_acc=1.0   val_acc=0.997   ← grok
epoch=200+  train_acc=1.0   val_acc=0.9998  ← locked in
```

**Diagnostic checks if it doesn't grok:**
- `weight_decay` must be ≥ 1.0; without it, never groks (Power et al. 2022).
- If train_acc never hits 1.0: LR too low or model too small.
- If val_acc never moves off chance even after train_acc=1: more epochs (try 5000) or check that the train/val split has no overlap (`tests/test_data.py`).

### SNN front-end — `src/encoding.py` + `src/snn_frontend.py`

What it tests: token → spike train conversion produces non-degenerate spike patterns.

**Healthy spike rates (per layer, at init, no training):**
- After `TokenSpikeEncoder`: 24% (token-input region)
- After SNN layer 0: 28%
- After SNN layer 1: 31%
- After SNN layer 2: 35%

**Diagnostic checks:**
- Rates near 0 → `v_th` too high or `embed_init_std` too low ([src/config.py:24-26](src/config.py#L24-L26)). We tuned to v_th=0.3, embed_init_std=1.5.
- Rates above 1 → residual connections are stacking spikes; that bug was caught and is now fixed (FF uses `FFLIFLayer` with no residual). If you see this on a new layer, check it doesn't add input spikes to output spikes.
- All layers reporting the same rate → something is shorting the layer (check that LIF state actually propagates through unrolling).

### JEPA core + backprop — `exp03_jepa_backprop.py`

What it tests: the embedding-prediction objective is learnable on modular arithmetic with vanilla backprop. Sanity check before swapping in FF.

**Healthy run** (200 epochs, train_frac=0.7):
```
epoch=0     train_mse=0.22  vic=0.84  train_acc=0.01  val_acc=0.01
epoch=100   train_mse=0.31  vic=0.78  train_acc=0.06  val_acc=0.01
epoch=180   train_mse=0.10  vic=0.88  train_acc=0.44  val_acc=0.33
epoch=199   train_mse=0.09  vic=0.88  train_acc=0.70  val_acc=0.61
```

**Diagnostic checks:**
- MSE collapses to ~0 immediately + accuracy at chance → predictor + EMA target encoder are too similar (collapse). The contrastive cross-entropy term (`--contrastive-w 1.0`) prevents this; if it's off, expect collapse.
- VIC loss stuck near 1.0 forever → embedding variance not growing; raise `vicreg_var_w` or check that the contrastive loss is on.
- Train and val acc rise together (no grokking gap) → expected here because `train_frac=0.7` is an easy split. Drop to `--train-frac 0.5` for a more grok-like curve.

### FF trainer on MNIST — `exp04_ff_mnist.py`

What it tests: the per-layer FF mechanic actually works for our SNN setup.

**Healthy run** (default args, ~1.5 min/epoch on GPU):
```
epoch=0     loss_L0=1.07  gap_L0=1.05  rate_L0=0.06  val_acc=0.83
epoch=3     loss_L0=0.57  gap_L0=2.92  rate_L0=0.07  val_acc=0.89
epoch=14    loss_L0=0.47  gap_L0=3.48  rate_L0=0.07  val_acc=0.90
epoch=93    --                                       val_acc≈0.92 (plateau)
```
Per-layer at epoch 14: gap_L0=3.48, gap_L1=4.85, gap_L2=3.26.

**Diagnostic checks:**
- Spike rates stuck at 0.0 → the `l2_normalize` rescale is missing. The fix is in [src/ff_trainer.py:18-23](src/ff_trainer.py#L18-L23): after `x / x.norm(...)`, multiply by `sqrt(D)` so per-dim values are unit-scale (LayerNorm-style). Without this, 784-dim MNIST inputs become ~0.036 per dim, way below v_th=0.3, so LIF never fires. **Top suspect for "FF MNIST broke"**.
- Loss stuck at 2.254 (= softplus(2) + softplus(-2)) and gap = 0 → discrimination signal is dead. Either the rescale bug above, or theta is set so high that goodness can never reach it, or layers are saturating identically on pos/neg.
- val_acc plateaus below 92% → likely capacity. Default is 3 layers × 64 LIF units (~58k params). Hinton's 98% used 4 × 2000 ReLU units. Bump `embed_dim` to 256 in [src/config.py:33](src/config.py#L33).

### FF trainer on MNIST with int4 weights — `exp05_ff_mnist_int4.py`

What it tests: 4-bit quantization-aware training on top of the working FF MNIST baseline. Same model and hyperparameters as exp04, only difference is `linear_cls=Int4Linear` ([src/quant.py](src/quant.py)). Master weights stay fp32 for the optimizer; every forward fake-quantizes them to int4 (signed, levels {-7..7}, per-output-channel scale); gradients use straight-through estimator.

**Healthy run** (15 epochs, side-by-side with fp32):

| Epoch | fp32 val_acc | int4 val_acc | Δ |
|-------|-------------:|-------------:|--:|
| 0     | 0.83 | 0.87 | +0.04 |
| 3     | 0.89 | 0.88 | −0.01 |
| 6     | 0.90 | 0.89 | −0.01 |
| 10    | 0.90 | 0.88 | −0.02 |
| 14    | 0.90 | 0.88 | −0.02 |

Final per-layer goodness gaps (epoch 14): fp32 = (3.48, 4.85, 3.26), int4 = (3.13, 4.56, 2.91). Slightly smaller gaps under quant — quant noise narrows the discrimination margin a bit but the qualitative behaviour is the same. Final weight-grid usage: 15/15/13 unique levels (out of max 15) per layer.

**Diagnostic checks:**
- val_acc near 10% (chance) but rates and gaps look like fp32 → STE backward is broken or weight is being detached somewhere; check `FakeQuantSTE.backward` returns the gradient unchanged ([src/quant.py:34-39](src/quant.py#L34-L39)).
- `count_unique_weight_levels` drops to 1 or 2 → weights are collapsing to all-zero, scale is being miscomputed (probably divided-by-zero); check the `scale.clamp(min=1e-8)` is present.
- val_acc starts above fp32 then dives → epoch-to-epoch instability is mildly higher under quant (we see ~0.04 jitter vs fp32's ~0.01); not a bug, just quant noise. Average over more epochs or use a small EMA on val_acc to read the trend.
- Δ vs fp32 grows past ~5 points → likely quant noise overwhelming the discrimination signal; bump `embed_dim` (more headroom per channel) or try per-tensor scale (less precise but more stable).

### FF trainer on modular arithmetic — `exp01_grokking_fp32.py`

What it tests: same FF mechanic on a hard relational task. Far slower than MNIST as expected.

**Healthy run** (200 epochs):
```
epoch=10    gap_L0=0.029   train_acc=0.011  val_acc=0.012   ← still chance
epoch=100   gap_L0=0.77    train_acc=0.077  val_acc=0.012
epoch=200   gap_L0=1.43    train_acc=0.20   val_acc=0.076   ← 7x chance
```
Per-layer gaps grow monotonically: L0=1.43, L1=1.94, L2=1.41 by epoch 200.

**Diagnostic checks:**
- Gap stays flat at zero → most likely the `l2_normalize` rescale (same as MNIST). Verify spike rates are non-zero in batch 0.
- Gap grows but val_acc stays at chance → the gap isn't large enough yet to produce reliable argmax over 97 candidates. Need many more epochs.

### FF on modular arithmetic, fp32 vs int4 long run — `exp01_grokking_fp32.py` with `--embed-dim 128 --v-th 0.3 --epochs 1500`

What it tests: does the FF + SNN combo grok modular arithmetic the way a Transformer does, and does the brain-likeness survive 4-bit quantization on a hard relational task?

**Headline (epoch 1499, both runs converged and plateaued ~epoch 1100–1200):**

| | fp32 | int4 | Δ |
|---|---:|---:|---:|
| gap_L0 | 1.43 | 1.22 | −15% |
| gap_L1 | 2.34 | 1.61 | −31% |
| gap_L2 | 2.25 | 1.44 | −36% |
| rate_L0 / L1 / L2 | 2.2% / 4.2% / 3.3% | 2.0% / 2.7% / 2.2% | int4 fires less |
| train_acc | 0.20 | 0.09 | −56% |
| val_acc | 0.007 | 0.006 | both ≈ chance (0.010) |

Int4 weights stayed on the grid (15/15/15 unique levels per layer at end).

**Interpretation:**
- FF *did* learn something: gaps opened to 1.4–2.3 in fp32 and train_acc reached 20× chance. Per-layer discrimination is real.
- But this is **pure memorization, not grokking**. The 97× ratio between train_acc and val_acc is the classic pre-grok plateau, and it never broke after 1300+ flat epochs. More epochs alone won't help — the gradient signal isn't growing.
- Compare to the Transformer baseline: 99.98% val acc at epoch 200. FF at the same task and epoch count: 0.7%. The Transformer's attention-based mixing across positions does something FF's per-layer goodness can't replicate.
- **Quantization cost scales with task difficulty.** On MNIST int4 cost ~1–2 acc points (signal was strong). Here int4 lost ~30% of the per-layer gap and ~half the memorization. Weak signals + quant noise compound badly.

**Diagnostic checks if your numbers differ:**
- Spike rates collapse to <1% mid-run → smart-stop should have caught it. If it didn't fire, lower `--rate-min` or shorten `--rate-warmup-epochs`.
- gap_L0 < 0.5 at epoch 200 → the FF is barely learning; widen, lower v_th, or raise lr (but our sweep found d128, v_th=0.3 was the sweet spot — see fix #7 below).
- val_acc starts climbing past 5% after epoch 1500 → that would be unexpected and worth investigating; we never saw this. Save the run.
- int4 weight levels collapse to 1–2 → quant scale is broken, see fix #6.

---

## Critical fixes & gotchas (chronological)

1. **(2026-05-12) v_th and embed_init_std tuning.** Default Norse LIF with v_th=1.0 and small embed init kept spike rates around 1%. Lowered v_th=0.3 and bumped embed_init_std=1.5 to hit 24-35% rates. See [src/config.py:24-30](src/config.py#L24-L30).

2. **(2026-05-12) Per-position SNN layer can't relate context to candidate.** First FF attempt fed [a, b, =, c'] as a 4-token sequence, but `SNNLayer` applies its Linear *per position*, so the layer literally cannot see whether c' matches (a+b) mod p. Fix: flatten the per-position embeddings into one feature vector before the SNN stack. See `_input_rate` and `SEQ_LEN * embed_dim` in [src/ff_trainer.py:96-100](src/ff_trainer.py#L96-L100).

3. **(2026-05-12) Residual connections inflate spike rates past 1.0.** When SNNLayer.dim_in==dim_out it adds the input spikes to the output. Over the FF stack this stacked rates above 1, making goodness unbounded and FF loss "winnable" by inflation alone. Fix: FF uses `FFLIFLayer` (no residual). See [src/ff_trainer.py:24-50](src/ff_trainer.py#L24-L50).

4. **(2026-05-12) Goodness as `mean` capped at 1; switched to `sum`.** With LIF rates in [0,1], `rate.pow(2).mean()` is bounded by 1 — so theta>1 is impossible to reach. Hinton's original uses sum. See [src/ff_trainer.py:53-56](src/ff_trainer.py#L53-L56).

5. **(2026-05-12 — the big one) `l2_normalize` divided by norm without rescaling.** Bare L2-normalization on a D-dim vector leaves per-dim values at ~1/√D. For 784-dim MNIST that's 0.036 per dim, way below v_th=0.3, so the next layer's LIF never fires. Fix: multiply by √D after normalisation (LayerNorm-style; whole-vector magnitude stays constant, per-dim scale stays unit). See [src/ff_trainer.py:18-23](src/ff_trainer.py#L18-L23). **First thing to suspect if FF stops learning after any refactor.**

6. **(2026-05-12) Int4 QAT plumbing.** To toggle between fp32 and int4 we plumbed a `linear_cls` kwarg through `FFLIFLayer` and `FFMNISTEncoder`. Bias kept in fp32, weights symmetric int4 with per-output-channel scale, STE for gradients. See [src/quant.py](src/quant.py). FF + 4-bit pairs naturally because there's no long backprop chain to accumulate quant error; each layer's local optimizer compensates for its own quant noise.

7. **(2026-05-12) Widening to 256 collapses spike rates with the FF stack on modular arithmetic.** Naïve assumption was "wider = more capacity = better grokking", but at `embed_dim=256` per-dim post-Linear current dropped enough that LIF rarely crossed v_th=0.3, rates fell to ~1%, and the FF loss collapsed to its `2·log(2)≈1.386` floor (gap=0). Lowering v_th overshoots in the other direction. **Sweet spot for our config is `embed_dim=128, v_th=0.3` (stock).** See [src/telemetry.py](src/telemetry.py)::SpikeRateMonitor for the smart-stop guard added to catch this kind of collapse early in long runs.

---

## Quick-debug checklist when FF stops learning

In order, fastest checks first:

1. Print spike rates from batch 0. If any layer reports ~0, suspect fix #5.
2. Print `g_pos.mean() - g_neg.mean()` for each layer in batch 0. If exactly 0 across all layers and stays 0 → discrimination signal dead, suspect fixes #2, #3, or #5.
3. If gaps open but val_acc is at chance after 100+ epochs → check the candidate-scoring loop in `classify` (it should compare goodness across ALL candidate labels, not just the true one).
4. If per-layer rates climb above 0.5 globally → suspect a residual or stacking bug (fix #3) or that LIF is in a fully-saturated regime (lower input current scale).
5. If only L0 learns and L1/L2 stay flat → the L2-normalize between layers is destroying too much information; try bumping `embed_dim` or removing the normalization on the path between layers (will need a different way to prevent magnitude blow-up, e.g. a layer-norm on rates).
