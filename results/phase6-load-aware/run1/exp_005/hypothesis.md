# Round 5 Hypothesis: Combine Round 3's Proven Step 0 Prior with Round 4's Low-Overshoot BESO + Symmetry-Denoised Sensitivities & Non-Repeating 1-Cell Polish

## Diagnosis of Round 3 (`exp_003`, kept, `1.5843`) vs Round 4 (`exp_004`, discarded, `1.6014`)
- Round 4 was a clean two-factor ablation:
  1. Changing Step 0 to quadratic `(1 - 0.72*x)^2` taper degraded Step 0 on all 3 cases (`0.1630 -> 0.1662`, `0.01597 -> 0.01912`, `0.01140 -> 0.01217`) by thinning tip flanges prematurely.
  2. Conversely, Round 4's smaller initial BESO trust region (`0.032 -> 0.022 -> 0.015 -> 0.010`) **eliminated Step 1 overshoot on all 3 cases**, achieved monotonic improvement on `cantilever_3d` across all 4 BESO steps, and set a **new all-time best on `multi_load_dev` (`0.01123` vs `0.01131`)** despite starting from a worse Step 0.
- Additionally, `exp_004` revealed a minor bug: when `k_swap == 1` and `staleness == 1`, `offset` remained `0`, causing Step 4 on `cantilever_2d` to repeat the exact same 1-cell swap as Step 3.

## Hypothesis
Combining **Round 3's proven Step 0 prior** with **Round 4's low-overshoot BESO schedule**, plus:
1. **Non-repeating 1-cell polish**: Trigger candidate rank offset at `staleness >= 1` whenever `k_swap == 1` (not only `staleness >= 2`) so no FEM call is ever wasted repeating a rejected 1-cell swap.
2. **Automatic transverse symmetry denoising**: When `domain`, `pads`, and `best_mask` are all mirror-symmetric across a transverse axis `ax >= 1`, average `sens_solid` and `sens_void` with their mirror reflection to cancel numerical FEM noise (automatically inactive on asymmetric domains such as L-brackets).

This should beat `exp_003` (`1.5843`) across all three development cases while maintaining 100% feasibility.
