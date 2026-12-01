# Round 2 Hypothesis: Gentle-Taper Flange-Dominant Prior + Adaptive Trust-Region Local-Stencil BESO

## Diagnosis of Round 1 (`exp_001`, score `1.6877`)
1. **Over-aggressive span taper (`0.55 * x`) and central-web bias in Step 0 prior**:
   - `cantilever_2d` started at `0.3742` and `cantilever_3d` started at `0.02857` (worse than random) because `1 - 0.55*x` starved the loaded half of the beam, and the central `z`-web bonus in 3D uniaxial stole material from the outer-`z` top/bottom flanges.
   - Meanwhile, `multi_load_dev` started at an excellent `0.01140` because its hollow-perimeter priority removed the inner neutral-axis core.
2. **Step 1 BESO blowup (3.4x–4.7x compliance spike on all 3 cases) & cross-section energy leakage**:
   - `swap_frac = 0.14` removed too many cells in one step, damaging load-bearing flanges/webs.
   - `sigma = 1.15` Gaussian blurring leaked high outer-flange bending energy into the adjacent neutral-axis void cells (1 voxel away), causing BESO on `multi_load_dev` to fill the low-leverage root core while removing tip outer skin.

## Hypothesis
1. **Gentle-taper flange-dominant Step 0 prior**: Reduce span taper from `0.55` to `0.22`, strongly prioritize outer bending flanges (`1.8 * dy^2` across full `z` width + mild outer-wall `0.20 * dz^2` for uniaxial `[1]`), and preserve the hollow-perimeter box for biaxial `[1, 2]`. This should slash Step 0 compliance on `cantilever_2d` and `cantilever_3d` without hurting `multi_load_dev`.
2. **Adaptive Trust-Region BESO with Tight Local Stencil**:
   - Start with safer `swap_frac = 0.065` (avoiding Step 1 blowup) and track `staleness = (step - 1) - best["params"]["step"]`, halving `swap_frac` whenever a move fails to improve `best`.
   - Replace wide Gaussian void extrapolation (`sigma = 1.15`) with a tight local filter (`sigma = 0.65`) and heavier raw-energy weighting (`0.75 * e_norm + 0.25 * smooth`) to prevent neutral-axis energy leakage.
