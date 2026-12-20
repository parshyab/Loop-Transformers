# Loop Transformers on Tiny-Shakespeare

Do **recurrent-depth ("looped") Transformers** — a small stack of blocks applied *K*
times, trading parameters for compute — actually help? This repo tests that on a fair
footing, with the experiment scoring itself via explicit `PASS`/`FAIL` checks.

## Models

| Model | Unique blocks | Effective depth (compute) |
|---|---|---|
| **Baseline-small** | 2 | 2 |
| **Baseline-deep** | 8 | 8 |
| **Looped** | 2 (shared) | 8 = 2 × K=4 |
| **Looped-random-K** | 2 (shared) | trained with K ∈ [2, 6] |

The looped model has roughly the **same parameters** as Baseline-small but roughly the
**same compute** as Baseline-deep. Those are the two comparisons that matter.

## What the experiment checks

Final validation loss is measured on **one fixed, seeded validation set shared by every
model**, then three hypotheses are checked automatically and written to
`results_fixed.json`:

- **H1 — equal parameters:** `Looped < Baseline-small`
- **H2 — equal compute:** `Looped ≤ Baseline-deep × 1.05`
- **H3 — healthy training (sanity):** `Baseline-deep < Baseline-small`

Run it and read the printed `[PASS]/[FAIL]` lines (and `results_fixed.json`) rather than
eyeballing the curves.

## Running

```bash
pip install torch numpy pandas matplotlib
python loop_transformers_fixed.py        # full run — use a GPU (e.g. Colab)
python loop_transformers_fixed.py --smoke # tiny/fast config, just checks the code runs
```

Or open `Loop_Transformers_Testing_on_Shakespeare_Database.ipynb` (set `SMOKE = False`
for real results). A GPU is strongly recommended for the full 6k-step run; `--smoke` /
`SMOKE = True` runs in seconds on CPU/MPS but is **not** meaningful for the hypotheses.

## Background: why an earlier version looked like a failure

An earlier run reported the looped models *losing* to a plain 2-layer baseline and
concluded recurrent depth "doesn't help." That conclusion was an artifact of the setup,
not the architecture:

1. **Unfair comparison.** Looped was pitched against Baseline-small as if equal-cost, but
   it uses ~4× the compute. The honest equal-compute rival is Baseline-deep — against
   which weight-sharing roughly *tied* while using a quarter of the parameters.
2. **Under-trained deep/looped models.** A single `lr=1e-3` for every model was too hot
   for depth-8 and for a weight-shared recurrent net, which stayed under-fit in 3k steps —
   that is why the tiny 2-layer model appeared to "win."
3. **Unstable loop.** The residual stream grew unbounded (the full input embedding was
   re-added every iteration with no normalization).
4. **Noisy, non-comparable scoring.** "Final loss" was a single last eval over 50 *random*
   batches, different for each model, so the sub-0.1 gaps between models were within noise.

## Fixes in this version

- **Per-model learning rates + longer warmup and more steps** so the deeper/recurrent
  models actually converge (`lr=1e-3` small, `lr=5e-4` deep & looped; 300-step warmup;
  6000 steps; cosine decay to a 10% floor).
- **Stabilised loop:** a learned input-injection **gate** (small init) plus a
  **per-iteration pre-norm** keep the residual stream bounded across deep unrolls — the
  standard Universal-Transformer recipe.
- **One fixed, seeded validation set** averaged over many batches, identical for every
  model, so the final ranking is signal rather than noise.
- **Self-scoring:** the fair equal-param / equal-compute comparisons are encoded as the
  H1–H3 checks above and emitted to `results_fixed.json`.

> Note: the numbers are produced by your own run (they depend on hardware and seed), so no
> fixed results table is baked into this README — the notebook/script print them and write
> `results_fixed.json`.

## Future work

- Extend training to 10k–50k steps; sweep the looped LR and `inject_gate` init.
- Vary shared-block count and loop count under a fixed compute budget.
- Add an ACT-style halting / fixed-point objective for adaptive depth.
