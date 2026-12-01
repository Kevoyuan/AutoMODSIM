# Round 3 Hypothesis: Shear-Web-Preserving Step 0 Priors (2D X-Truss / 3D Box Web) + Anisotropic BESO Filtering

## Diagnosis of Round 2 (`exp_002`, score `1.6621`)
1. **Root cause of high Step 0 compliance on `cantilever_2d` (`0.3298`) and `cantilever_3d` (`0.03034`)**:
   - In both 2D and 3D uniaxial `[1]`, the Step 0 priority was dominated solely by `1.8 * dy^2` with `web_score = 0.0` (2D) or `0.20 * dz^2` (3D).
   - Consequently, at 75% volume, the entire neutral-axis midplane (`y ≈ ny/2`) was hollowed out from root to tip, **completely severing shear transfer between the top and bottom flanges** (creating two decoupled parallel beams instead of a single I-beam/truss).
   - By contrast, `multi_load_dev` (`[1, 2]`) kept solid outer `z`-walls via `max(dy, dz)^2`, acting as full-height shear webs and achieving `0.01142` at Step 0.
2. **Stagnant BESO on `multi_load_dev`**:
   - Isotropic void sensitivity leaked high bending energy transversely from outer flanges into the root neutral-axis core; additionally, when `staleness >= 2`, `k_swap` clamped to `1` and repeated the exact same 1-cell swap at Steps 3 and 4.

## Hypothesis
1. **Shear-web-preserving Step 0 priors**:
   - **2D**: Combine top/bottom flanges (`1.5 * dy^2`) with an X-truss diagonal shear web (`1.05 * max(exp(-4.5*d1^2), exp(-4.5*d2^2))`) and moderate tip taper (`1 - 0.30*x`), ensuring rigid shear triangulation between flanges while hollowing low-stress interior pockets and unloaded tip corners.
   - **3D Uniaxial (`[1]`)**: Use `max(1.6 * dy^2, 1.1 * dz^2) + 0.15 * (dy^2 + dz^2)` so outer `z` walls remain 100% solid as full-height shear webs while the inner core is hollowed out.
2. **Anisotropic BESO void filter + non-repeating stale swaps**:
   - Weight axial (`x`) solid neighbors `1.0` vs transverse (`y, z`) neighbors `0.35` when extrapolating strain energy to void cells, suppressing transverse bending-energy leakage into neutral-axis voids.
   - On stale steps (`staleness >= 1`), shift candidate rank offset / slightly perturb sensitivity blend so BESO never repeats an already-rejected swap.
