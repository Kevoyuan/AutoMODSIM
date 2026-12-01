# Round 4 Hypothesis: Domain-Normalized Void Growth (Anti-Protrusion BESO) + Beam-Energy 3D Uniaxial Prior

## Diagnosis of Round 3 (`exp_003`, score `1.6068` — KEPT, down from `1.8065`)
1. **Major Win on 2D**: Full-height flanges + X-truss shear web + backtracking BESO dropped `cantilever_2d` from `0.2041` to **`0.1588`** (17.5% below baseline `0.1925`).
2. **Root Cause of Stalled BESO on 3D (`cantilever_3d` & `multi_load_dev`)**:
   - In Round 3, `void_score` was normalized by `gaussian_filter(best_mask)` (average neighbor energy). This gave artificially high scores to void cells touching only **one** high-energy face, causing BESO to grow isolated 1-face surface bumps (which carry near-zero load due to free exterior corners) while removing load-bearing wall cells!
   - Furthermore, on `cantilever_3d`, once backtracking reached `k_swap=1`, Steps 3 and 4 proposed the **exact same mask** (`0.016073742183038087`), wasting an FEM call.
3. **3D Uniaxial Step 0 (`0.01604` vs baseline `0.01595`)**:
   - Carving uniform full-length I-beam recesses removed material from the high-bending-moment root (`x=1..3`) while retaining unloaded tip flange corners (`x=8..9`).

## Mechanical & Algorithmic Hypothesis
1. **Asymmetric BESO Sensitivity Normalization (Anti-Protrusion)**:
   - Keep **solid retention** biased toward true element strain energy (`0.80 * e + 0.20 * solid_norm_filter`) so thin walls are never diluted by adjacent voids.
   - Switch **void growth** to **domain-normalized** filtering (`gaussian_filter(e_pos) / gaussian_filter(domain)`) multiplied by a face-contact factor (`(n_solid_face_nbrs / max_faces)^0.5`). Void cells at concave corners or multi-face load junctions now score much higher than 1-face isolated protrusions, enabling BESO to genuinely stiffen 3D structures.
   - Add **anti-stagnation diversity** when backtracking hits `k_swap <= 2` (`fails >= 2`): shift candidate selection rank by `fails - 1` so no two steps ever evaluate the identical mask.
2. **Timoshenko Beam Strain-Energy Prior for 3D Uniaxial**:
   - Combine quadratic cantilever bending energy `(1 - 0.65 * x)^2 * d_y^2` with transverse shear energy `0.38 * (1 - d_y^2)` and an I-beam web recess preference `-0.45 * (1 - d_y^2) * d_z^2` to concentrate material at the high-moment root while tapering unloaded tip corners and hollowing low-stress mid-span side recesses.

## Expected Outcome
- `cantilever_3d` drops below `0.0150` (beating baseline `0.01595`).
- `multi_load_dev` breaks below `0.01142` via anti-protrusion BESO.
- `cantilever_2d` maintains or improves upon `0.1588`, pushing overall score below `1.52`.
