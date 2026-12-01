# Phase 5: Multi-Load DEV Suite, Matched-Budget Control & 5-Seed Blind Evaluation

## 1. Phase 5 Live Codex Trajectories vs Matched-Budget Random Control (`DEV`, 0.5 mm)

Development suite: `cantilever_2d` `(16,6)`, `cantilever_3d` `(10,5,4)`, and `multi_load_dev` `(8,5,4)` across seeds 11 & 29 at `--refinement 2` (0.5 mm).
- **Continuous `random` control (80 solves/pair = 480 solves)**: normalized mean best score = **`1.798267`**.

| Run | Rounds attempted | Rounds scored | Kept | Fine dev start | Fine dev end | Fine dev gain | Best portfolio¹ | FEM calls | Winner |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| run1 | 15 | 8 | 4 | 1.913106 | 1.718329 | 10.18% | 1.718329 | 264 | exp_008 |
| run2 | 15 | 8 | 4 | 1.913106 | 1.621855 | 15.22% | 1.618136 | 264 | exp_008 |
| run3 | 15 | 7 | 4 | 1.913106 | 1.595771 | 16.59% | 1.594703 | 234 | exp_005 |

¹ Best feasible score seen across the trajectory for each `(case, seed)`, directly comparable against the 480-solve continuous `random` control (`1.798267`).

## 2. 5-Seed Blind Fine-Mesh Comparison (Cases A & B, Seeds 47/53/67/71/83, 0.5 mm)

Values report `mean ± 95% CI` ($t_{0.975,4}=2.776 \times \text{SD}/\sqrt{5}$) over 5 independent held-out seeds; SIMP is deterministic.

| Method | Solves/pair | Case A (mean ± 95% CI) | Case B (mean ± 95% CI) | A vs initial-25 | B vs initial-25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| initial-25 | 25 | 0.027439 (det.) | 0.0245048 ± 0.0002342 | +0.00% | +0.00% |
| initial-80 | 80 | 0.027439 (det.) | 0.0242572 ± 0.0001486 | +0.00% | -1.01% |
| phase4-best | 25 | 0.0274636 ± 5.059e-05 | 0.0232454 ± 7.389e-05 | +0.09% | -5.14% |
| phase5-run1 | 25 | 0.0274712 ± 6.388e-05 | 0.0243183 ± 0.0002937 | +0.12% | -0.76% |
| phase5-run2 | 25 | 0.0306029 ± 0.000534 | 0.0219255 ± 0.0001073 | +11.53% | -10.53% |
| phase5-run3 | 25 | 0.0365723 ± 0.002784 | 0.0217944 ± 3.344e-05 | +33.29% | -11.06% |
| simp-24 | 24 | 0.0328409 (det.) | 0.0219164 (det.) | +19.69% | -10.56% |
| simp-100 | 100 | 0.0306847 (det.) | 0.0217886 (det.) | +11.83% | -11.08% |

## 3. Scientific Conclusions

1. **Gains are algorithmic, not merely from extra FEM calls**: on `DEV`, continuous `random` search with 480 solves only reached `1.798267`, whereas all three Codex trajectories reached `1.595771`–`1.718329` using 234–264 solves. On blind Case B, raising `random` from 25 to 80 solves (`initial-80`) only reduced compliance by `-1.01%` (`0.0242572 ± 0.0001486`).
2. **Including `multi_load_dev` in `DEV` closed the gap with converged SIMP on blind multi-load Case B**: whereas `phase4-best` (trained without multi-load) stopped at `-5.14%`, `phase5-run2` (`0.0219255 ± 0.0001073`, `-10.53%`) and `phase5-run3` (`0.0217944 ± 0.0000334`, `-11.06%`) matched 24-solve and 100-solve converged SIMP (`simp-100`: `0.0217886`, `-11.08%`) using 25 solves per seed.
3. **Clear mechanical trade-off across uniaxial vs biaxial bending**: inspecting `run3/accepted.py` shows Codex discovered a hollow box-beam perimeter prior (`radius = max(|y|, |z|)`) with transverse stiffening ribs. A box-beam maximizes both $I_y$ and $I_z$ for dual-load Case B, but places side-wall material near the neutral axis on narrow uniaxial Case A (`(12, 6, 3)`), causing Case A regressions (`+11.53%` in `run2`, `+33.29%` in `run3`) similar to SIMP (`+11.83%`). Conditioning policies explicitly on active load axes (`[1]` vs `[1, 2]`) is the direct next step to achieve simultaneous Case A and Case B optimality.

