# Hypothesis - Round 005

## Diagnosis of Round 4 (`exp_004`, score `1.583632`)
1. **Round 4's `step=0` multiplicative moment taper + 2D X-truss web achieved a major jump**:
   - `cantilever_2d` improved `0.1830 -> 0.1589` (`step=0` dropped `0.3298 -> 0.1794`).
   - `cantilever_3d` improved `0.01609 -> 0.01581` (`step=0` dropped `0.02430 -> 0.01749`).
2. **Two remaining bottlenecks observed in `exp_004`**:
   - On `cantilever_3d` (`step=0`), `web_bonus = 0.32 * u_other^2` left a small 3-cell gap along the mid-height side shear web (`z=0, nz-1`), slowing `step=0 -> 2` convergence.
   - On `multi_load_dev`, `exp_004` finished at `0.011122` vs `exp_003`'s `0.010980`: linear normalization of `filtered_e` by global `max(filtered_e)` compresses mid-span and tip strain energies (`0.01..0.05`) below the `0.06..0.14` analytical tie-breaker `prior_w`, biasing BESO away from true FEM load-balancing across `by_load[0]` and `by_load[1]`.

## Hypothesis
1. **Full Side Shear Web for 3D Uniaxial `step=0`**: Increasing `web_bonus` from `0.32` to `0.38` closes the mid-height side-web gap on `cantilever_3d` while preserving the 2D and biaxial `step=0` layouts.
2. **Square-Root Stress-Scaled Sensitivity & True Tie-Breaker Prior (`steps 1..4`)**: Applying `sqrt(filtered_e)` (proportional to stress/strain magnitude, preserving exact monotonic rank) and lowering `prior_w` to `0.015` prevents pad-corner energy spikes from drowning out mid-span/tip FEM sensitivities, while a crisp late schedule (`0.045 -> 0.030 -> 0.018 -> 0.010`) improves fine-grained BESO convergence across all three cases.
