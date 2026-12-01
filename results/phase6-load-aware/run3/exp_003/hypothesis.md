# Hypothesis - Round 003

## Diagnosis of Round 2 (`exp_002`, score `1.679469`)
1. **Connectivity-preserving sequential BESO worked as predicted**: Eliminated all `step=1` compliance spikes on uniaxial cases and yielded monotonic improvement (`0.3298 -> 0.1804` on `cantilever_2d`, `0.0243 -> 0.01613` on `cantilever_3d`).
2. **Remaining weakness #1 — Unloaded free-end corners still present at `step=0` in 2D/3D uniaxial**:
   - In `exp_002`, `cone_penalty` normalized excess distance by full `shape[ax]` and used weight `0.90`, so unloaded corners `(x=nx-1, y=0/ny-1)` still scored `~0.72 > 0.5` and remained occupied at `step=0` (`0.3298` on `cantilever_2d`). BESO then spent all 4 steps peeling off these free-end corners.
3. **Remaining weakness #2 — Coarse-grid filter bleed in BESO**:
   - The 3x3(x3) diagonal filter bled high strain energy from root flanges into the neutral-axis void core, causing `multi_load_dev` `step=1` (`8%` swap) to move outer-shell material into the low-lever root core (`0.01148 -> 0.01607`).

## Hypothesis
1. **Tighter Free-End Taper Cone at `step=0`**: Normalizing cone excess by `half_span` with slope `0.85` and weight `1.6` will trim unloaded free-end corners immediately at `step=0`, shifting volume to the mid-span flanges and shear web so `step=0` starts much closer to optimal on `cantilever_2d` and `cantilever_3d`.
2. **Face-Only Sensitivity Filter & Moderated Swap Schedule (`steps 1..4`)**: Replacing the 3x3(x3) diagonal kernel with a crisp face-neighbor filter (preserving solid self-energy `0.75 * E_self + 0.25 * E_face_avg` while scoring void cells by `sum_face(E) / dom_deg`) and using a moderated swap schedule (`0.055 -> 0.04 -> 0.025 -> 0.015`) will prevent neutral-core bleed and improve all three cases, including `multi_load_dev`.
