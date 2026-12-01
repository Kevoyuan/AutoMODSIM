# Round 3 Hypothesis: Full-Height Flange + Truss/I-Beam Shear-Web Prior & Backtracking BESO

## Diagnosis of Round 2 (`exp_002`, score `1.8065` — KEPT, down from `1.9131`)
1. **Solid-Normalized BESO Eliminated All Compliance Spikes**: Fixing void dilution completely removed the 3×–10× Step-1 crashes. Compliance descended monotonically on `cantilever_2d` (`0.4898 -> 0.2469 -> 0.2054 -> 0.2041`) and `cantilever_3d` (`0.02120 -> 0.01904 -> 0.01846 -> 0.01829 -> 0.01811`).
2. **Remaining Bottleneck 1 — Uniaxial Step 0 Over-Tapered Outer Flanges**: The Round 2 `sqrt(1 - 0.78*x)` envelope cut off the top/bottom outer flanges (`|d_y|=1`) beyond mid-span, severely reducing effective section height $H$ (bending stiffness scales as $H^3$). BESO spent all 4 steps moving material back to the outer flanges, ending at `0.2041` (2D) and `0.01811` (3D) vs baseline `0.1925` / `0.01595`.
3. **Remaining Bottleneck 2 — Fixed BESO Step Size Overshot Near Optimum**: On `multi_load_dev`, Step 0 already reached `0.01142` (18–26% better than baseline), so Steps 1–2 (`5.5%` and `4.0%` swaps) overshot (`0.01251`, `0.01161`), leaving insufficient fine-grained steps to improve below `0.01142`.

## Mechanical & Algorithmic Hypothesis
1. **Full-Height Flange + Shear-Web/Truss Step 0 Prior (Uniaxial)**:
   - Preserve full-height top/bottom outer flanges along nearly the entire span (only gently chamfering the extreme tip corners `x > 0.82`) to maximize $I_y \propto H^3$.
   - In **2D**, carve internal lightening holes in the neutral-axis core while retaining X-braced diagonal shear webs (Warren/X-truss) connecting top and bottom flanges, eliminating Vierendeel bending without sacrificing height.
   - In **3D uniaxial**, carve I-beam side recesses in the mid-height web (`|d_y| < 0.7, |d_z|` large) while keeping full-width top/bottom flanges and a continuous centered shear web.
   - In **3D biaxial**, retain the high-performing tapered hollow-box cross-section (`0.01142` at Step 0).
2. **Adaptive Backtracking Line-Search BESO (Steps 1..4)**:
   - Track consecutive failed steps via `fails = step - best["params"]["step"] - 1`. When a step fails to improve `best`, halve the swap count (`k_swap`) to perform fine-grained local refinement (down to 1–2 cells) instead of repeatedly overshooting near the optimum.
   - Slightly bias solid retention toward true element strain energy (`0.80 * e + 0.20 * sens_solid`) for sharper discrete sensitivity ranking.

## Expected Outcome
- Immediate Step-0 compliance below `0.19` on `cantilever_2d` and below `0.0155` on `cantilever_3d`.
- Fine-grained BESO refinement below `0.0114` on `multi_load_dev` and further reductions on 2D/3D uniaxial cases, pushing overall score well below `1.65`.
