# Phase 4: Fine-Mesh Evaluator (`--refinement 2`) & Converged SIMP Study

## 1. Evaluator Sanity Check (Phase 3 Frozen Policies on DEV)

Scoring the frozen Phase 3 policies (`budget=5`, `cantilever_2d` & `cantilever_3d`, seeds 11 & 29) under both 1.0 mm (`refinement=1`) and 0.5 mm (`refinement=2`):

| Policy | Coarse score (1.0 mm) | Fine score (0.5 mm) | Fine vs initial |
| --- | ---: | ---: | ---: |
| initial | 1.408802 | 1.614299 | +0.00% |
| prior | 1.311775 | 1.516488 | -6.06% |
| run1 | 1.294622 | 1.444304 | -10.53% |
| run2 | 1.262547 | 1.439932 | -10.80% |
| run3 | 1.272267 | 1.424438 | -11.76% |

On the 1.0 mm grid, `run2` ranked ahead of `run3` (`1.262547` vs `1.272267`), whereas on 0.5 mm `run3` ranked best (`1.424438` vs `1.439932`), matching `run3`'s blind Case B advantage.

## 2. Phase 4 Live Codex Trajectories (`--refinement 2`, 0.5 mm)

| Run | Rounds attempted | Rounds scored | Kept | Fine dev start | Fine dev end | Fine dev gain | FEM calls | Winner |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| run1 | 15 | 15 | 5 | 1.614299 | 1.438109 | 10.91% | 315 | exp_011 |
| run2 | 15 | 14 | 4 | 1.614299 | 1.559764 | 3.38% | 295 | exp_008 |
| run3 | 15 | 15 | 4 | 1.614299 | 1.406626 | 12.86% | 315 | exp_012 |

## 3. Blind Fine-Mesh Comparison (Cases A & B, 0.5 mm)

Search policies receive 25 charged solves per (case, seed) over seeds 53 and 83 (100-proposal cap); each selected geometry is evaluated at half mesh spacing (`level=2`). `simp-24` and `simp-100` report deterministic SIMP after 12 and 50 iterations (24 and 100 total soft+binary solves).

| Method | Case A fine compliance | Case B fine compliance | A vs initial | B vs initial |
| --- | ---: | ---: | ---: | ---: |
| initial | 0.027439 | 0.0246473 | +0.00% | +0.00% |
| phase3-best | 0.0276575 | 0.0231746 | +0.80% | -5.97% |
| phase4-run1 | 0.0274377 | 0.0232289 | -0.00% | -5.75% |
| phase4-run2 | 0.0274285 | 0.0245499 | -0.04% | -0.40% |
| phase4-run3 | 0.0275115 | 0.0241629 | +0.26% | -1.97% |
| simp-24 | 0.0328409 | 0.0219164 | +19.69% | -11.08% |
| simp-100 | 0.0306847 | 0.0217886 | +11.83% | -11.60% |

## 4. Scientific Conclusions

1. **Fine-mesh scoring (`--refinement 2`) fixed coarse-grid ranking distortion on DEV**: on Phase 3 policies, 1.0 mm evaluation misranked `run2` ahead of `run3`, whereas 0.5 mm evaluation ranked `run3` best, consistent with blind Case B.
2. **Coarse-grid regression on blind Case A was mitigated, not turned into a clear win**: unlike Phase 3 (`+0.52%` to `+0.80%` worse than `initial`), `phase4-run1` (`-0.00%`) and `phase4-run2` (`-0.04%`) matched `initial` on Case A, and `phase4-run3` had a smaller regression (`+0.26%`). However, none substantially improved Case A over `initial`.
3. **Cross-domain overfitting to the 5-proposal DEV suite remains**: `phase4-run3` achieved the largest development gain (`12.86%`), yet `phase4-run1` (`10.91%`) transferred much better on Case B (`-5.75%` vs `-1.97%`) and broke even on Case A.
4. **Converged SIMP strongly beats all LLM-discovered policies on multi-load Case B**: at 24 and 100 total solves (`simp-24`: `-11.08%`, `simp-100`: `-11.60%`), SIMP achieved roughly twice the Case B compliance reduction of the best autonomous policy (`-5.75%`), while remaining weaker than the discrete heuristics on single-load Case A under the 6-neighbor binary projection.

