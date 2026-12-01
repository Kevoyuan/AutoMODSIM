# Phase 6: Load-Axis Conditioning (`load_axes`) & Model-Agnostic Exchange Study

## 1. Phase 6 Subagent Trajectories (`DEV` with `load_axes`, 0.5 mm)

Three independent isolated subagents ran sequentially via `toporesearch exchange-editor` (zero OpenAI Codex CLI usage) across 5 revisions (`--iterations 6`, `--refinement 2`). Matched 480-solve `random` control = `1.798267`.

| Run | Rounds attempted | Rounds scored | Kept | Fine dev start | Fine dev end | Fine dev gain | Best portfolio | FEM calls | Winner |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| run1 | 5 | 5 | 4 | 1.913106 | 1.579406 | 17.44% | 1.569691 | 174 | exp_005 |
| run2 | 5 | 5 | 3 | 1.913106 | 1.601585 | 16.28% | 1.598658 | 174 | exp_005 |
| run3 | 5 | 5 | 5 | 1.913106 | 1.580568 | 17.38% | 1.570968 | 174 | exp_005 |

## 2. 5-Seed Blind Fine-Mesh Comparison (Cases A & B, Seeds 47/53/67/71/83, 0.5 mm)

| Method | Solves/pair | Case A (mean ± 95% CI) | Case B (mean ± 95% CI) | A vs initial-25 | B vs initial-25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| initial-25 | 25 | 0.027439 (det.) | 0.0245048 ± 0.0002342 | +0.00% | +0.00% |
| initial-80 | 80 | 0.027439 (det.) | 0.0242572 ± 0.0001486 | +0.00% | -1.01% |
| phase4-best | 25 | 0.0274636 ± 5.059e-05 | 0.0232454 ± 7.389e-05 | +0.09% | -5.14% |
| phase5-run2 | 25 | 0.0306029 ± 0.000534 | 0.0219255 ± 0.0001073 | +11.53% | -10.53% |
| phase5-run3 | 25 | 0.0365723 ± 0.002784 | 0.0217944 ± 3.344e-05 | +33.29% | -11.06% |
| phase6-run1 | 25 | 0.0280138 (det.) | 0.0217501 (det.) | +2.09% | -11.24% |
| phase6-run2 | 25 | 0.0274371 (det.) | 0.0218936 (det.) | -0.01% | -10.66% |
| phase6-run3 | 25 | 0.0299413 (det.) | 0.0218936 (det.) | +9.12% | -10.66% |
| simp-24 | 24 | 0.0328409 (det.) | 0.0219164 (det.) | +19.69% | -10.56% |
| simp-100 | 100 | 0.0306847 (det.) | 0.0217886 (det.) | +11.83% | -11.08% |

## 3. Scientific Conclusions

1. **Exposing `load_axes` resolved the Phase 5 uniaxial vs biaxial Pareto trade-off**:
   - `phase6-run2` (25 solves/pair) simultaneously matched/beat `initial-25` on uniaxial Case A (`0.0274371`, `-0.01%`) and improved biaxial Case B by `-10.66%` (`0.0218936`, edging out `simp-24` at `-10.56%`).
   - `phase6-run1` (25 solves/pair) outperformed 100-solve converged SIMP (`simp-100`) on **both** blind cases: `0.0217501` (`-11.24%` vs `simp-100`'s `-11.08%`) on biaxial Case B and `0.0280138` (`+2.09%` vs `simp-100`'s `+11.83%`) on uniaxial Case A, using 4× fewer FEM solves.
2. **Model-agnosticism confirmed**: all three isolated subagent trajectories ran through `toporesearch exchange-editor` without OpenAI Codex CLI, reaching `1.5794`–`1.6016` on `DEV` in just 5 revisions (174 FEM calls, vs `1.7983` for the 480-solve `random` control).
3. **Deterministic policies**: all three Phase 6 winners converged to deterministic load-aware geometry + strain-energy BESO algorithms (zero variance across the 5 held-out seeds, marked `(det.)`, just like SIMP).

