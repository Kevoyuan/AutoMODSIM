# Hypothesis - Round 004

## Diagnosis of Round 3 (`exp_003`, score `1.657658`)
1. **Face-only BESO filter + moderated swap schedule succeeded**: Eliminated `multi_load_dev` spikes and improved `multi_load_dev` to `0.010980` (`step=4`), while `cantilever_3d` improved to `0.016089`.
2. **Why `step=0` was still identical on `cantilever_2d` (`0.3298`) and `cantilever_3d` (`0.0243`)**:
   - In `exp_003`, `step=0` score combined `lever_score + 0.35 * taper` additively, so outer flanges near the zero-moment tip (`lever = 1.0`) still outranked thicker root layers (`lever = 0.51`).
   - Furthermore, when loaded pads span the cross-section (`cone_penalty = 0`), `ndim == 2` hollowed out a single continuous horizontal slot along the mid-height neutral axis (`y ≈ ny/2`) with no intermediate shear-web ribs connecting top and bottom flanges across mid-span, causing uncoupled flange bending (`0.3298`).

## Hypothesis
1. **Multiplicative Bending-Moment Weighting**: Weighting `lever_score` (and 3D uniaxial `web_bonus`) by `moment_weight = 0.45 + 0.55 * (1 - x/L)` naturally tapers flange thickness from clamped root to loaded tip even when `cone_penalty = 0`.
2. **2D Shear-Web Truss Modulation**: Adding a periodic X-truss web preference in 2D (`0.45 * (1 - 0.25*x/L) * max(cos^4(...))`) breaks the neutral-axis void into discrete lightening holes separated by diagonal/vertical shear ribs, coupling top and bottom flanges at `step=0` and sharply lowering `cantilever_2d` initial compliance.
3. **Finer BESO Schedule (`0.045 -> 0.030 -> 0.020 -> 0.012`)**: Since `step=0` starts closer to optimal, smaller swaps avoid overshooting on `multi_load_dev` and `cantilever_3d` while converging smoothly.
