# Hypothesis - Round 002

## Diagnosis of Round 1 (`exp_001`, score `1.804888`)
1. **`step=0` analytical initializer**:
   - `multi_load_dev` (`load_axes=[1, 2]`) improved strongly to `0.011403` at `step=0` because biaxial outer walls acted as continuous shear webs.
   - However, uniaxial cases (`cantilever_2d`: `0.3298` vs random `0.1925`; `cantilever_3d`: `0.0414` vs random `0.0160`) performed poorly at `step=0` because:
     (a) `-0.45 * slack_norm` penalized outer flanges near the loaded end while favoring the neutral axis;
     (b) outer free-end corners outside the shear cone to the loaded pad retained high `lever_score = 1.0`, starving the shear web connecting top/bottom flanges to the loaded pad;
     (c) in 3D uniaxial (`load_axes=[1]`), no I-beam/box shear web was prioritized along non-loaded transverse axes.
2. **`steps 1..4` BESO refinement**:
   - Batch-removing `12%` of solid cells at `step=1` without checking cut-vertices/articulation severed shear webs, causing severe compliance spikes (`0.33 -> 3.02` on `cantilever_2d` and `0.0114 -> 0.0263` on `multi_load_dev`), wasting a step.

## Hypothesis
1. **Load-Cone & Shear-Web-Aware Step 0**: Suppressing unloaded free-end corners outside the geodesic/cone envelope of the loaded pad, adding a gentle shear-web spine for uniaxial 3D bending, and reducing `slack_norm` penalty to excess detours only will substantially lower `step=0` compliance on `cantilever_2d` and `cantilever_3d` while preserving `multi_load_dev` quality.
2. **Connectivity-Preserving Sequential BESO (`steps 1..4`)**: Removing lowest-sensitivity cells one at a time while rejecting moves that disconnect `mask` (via local 3x3/3x3x3 neighborhood check + BFS fallback) with a moderated schedule (`0.08 -> 0.06 -> 0.04 -> 0.025`) will eliminate `step=1` compliance spikes and yield smooth, monotonic BESO improvement.
