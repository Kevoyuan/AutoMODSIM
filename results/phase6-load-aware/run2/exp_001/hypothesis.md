# Round 1 Hypothesis: Load-Axis-Aware Structural Prior + Connectivity-Preserving BESO

## Observation from Baseline (`exp_000`)
- Baseline random sampling achieves normalized mean compliance score `1.9131` with poor feasibility (`0.6` on `cantilever_2d`, `0.8` on `cantilever_3d_29` and `multi_load_dev_29`) due to frequent `disconnected solid` proposals.
- On `multi_load_dev` (`load_axes=[1, 2]`), random designs exhibit large compliance imbalance between axis-1 and axis-2 loads (e.g., `0.0101` vs `0.0252` and `0.0113` vs `0.0360`), because material is not distributed symmetrically across both bending axes.
- Each episode has a tight budget of 5 steps (`step = 0..4`), and `best["energy"]` provides the exact element strain energy field after each feasible evaluation.

## Mechanical & Algorithmic Hypothesis
1. **Step 0 (Load-Axis-Aware Bending Prior)**: Placing material to maximize the bending second moment of area along all active `load_axes` (forming an I-beam flange profile for uniaxial `[1]` and a hollow box/tube cross-section for biaxial `[1, 2]`) weighted by cantilever bending moment `(1 - c * x/L)` will immediately produce a stiff, 100% feasible initial design on both rectangular and non-rectangular domains.
2. **Steps 1..4 (Sensitivity-Filtered BESO Swap)**: Since compliance sensitivity with respect to element density is proportional to negative element strain energy (`-E_e`), applying normalized Gaussian sensitivity filtering to `best["energy"]` to extrapolate sensitivities to neighboring void cells and performing decaying-step-size (`10% -> 6% -> 3.5% -> 2%`) swaps of highest-sensitivity void neighbors for lowest-sensitivity removable solid cells—while strictly preserving face-connectivity—will monotonically reduce compliance across all 2D, 3D uniaxial, and 3D biaxial cases.

## Expected Outcome
- 100% feasible rate on all cases/seeds.
- Substantial reduction in normalized mean compliance score compared to `1.9131`.
