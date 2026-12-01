# Phase 7 frozen-strategy transfer

Phase 6 Run 1 cleared the preregistered 3 percentage point margin in three of four configurations at both audit mesh spacings. The remaining case, a rectangular domain under dual-axis loading, was within the margin against same-budget SIMP.

| Geometry | Load axes | Primary baseline | Phase 6 advantage at 0.5 mm | At 0.333 mm | Interpretation |
|---|---|---|---:|---:|---|
| Rectangle 11 × 5 × 4 | z | SIMP-24 | 11.51% | 13.40% | Advantage at both levels |
| Rectangle 11 × 5 × 4 | y, z | SIMP-24 | 0.75% | 0.13% | Within margin |
| L-bracket 10 × 6 × 3 | z | Hybrid-24 | 12.54% | 13.73% | Advantage at both levels |
| L-bracket 10 × 6 × 3 | y, z | Hybrid-24 | 25.26% | 25.79% | Advantage at both levels |

Advantage is the compliance reduction relative to the primary baseline. Hybrid uses the median of seeds 53 and 83 within each case. The two Hybrid seeds produced the same winning mask within each L-bracket load configuration. Each primary comparison used the same winner volume within its case, 165 design cells on the rectangle and 87 on the L-bracket. The Phase 6 strategy also had lower compliance than the secondary hybrid baseline in both rectangles at both meshes. See [per-episode results](summary.json).

## Public calibration and execution

The largest change in the paired advantage from 0.5 mm to 0.333 mm was 2.49 percentage points on the public L-bracket. The change on the public long cantilever was 1.15 points. This set the 3-point margin before selecting exact final case dimensions. The first calibration batch completed both bracket runs. Its rectangle trials were incomplete after timeouts and one worker permission error, then completed in a separate retry with two workers and a 240-second limit per stage. The initial incomplete rows remain in the local run directory. The completed calibration rows are embedded in the [preregistration](preregistration.json).

All 14 final episodes completed, with 336 search FEM calls and 28 separate audit calls. Both audit levels used the same hashed binary mask in each episode. Per-episode search wall times were 22.9–28.1 seconds for Phase 6 and 5.8–7.5 seconds for SIMP under this run setup. The 24-call result shows a quality difference on some cases at a common call budget. End-to-end speed depends on each method’s work per call.

The final sample contains two new dimensions within known geometry families on a 1 mm search grid, each evaluated with two load configurations and the existing end constraints. SIMP's rectangular-domain restriction determines the baseline choice for the L-bracket. Estimating the outer Agent's contribution requires a separate development comparison against a strong non-LLM search, such as hand-written BESO, at a matched budget.

## Reproduce the final run

Run from the repository root with the archived strategy and matching evaluator sources. The maintained [runner](evaluate.py) checks the original registration and records its own execution hash through the [documented runner revision](runner_revision.json). Use the byte-for-byte [frozen runner](evaluate_frozen.py) in the same command to reproduce the original evaluator fingerprint. Use a fresh output directory.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python results/phase7-transfer/evaluate.py \
  results/phase7-transfer/final-plan.json runs/phase7-transfer/replay --workers 2
```

The [protocol](protocol.md) documents the case-selection rule and scoring. The [final case manifest](final-plan.json) records the selected dimensions, loads, seeds and budgets. The local run output contains trial traces and winning masks.
