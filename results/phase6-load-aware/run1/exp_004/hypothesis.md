# Round 4 Hypothesis: Bending-Moment-Squared Tapered Prior (`(1 - c*x)^2 * r^2 + shear_web`) + Smaller Step-1 BESO Trust Region

## Diagnosis of Round 3 (`exp_003`, score `1.5843`)
1. **Suboptimal axial material distribution in Step 0**:
   - Round 3's linear taper `1 - 0.30*x` kept nearly full cross-sections near the low-moment free tip (`x ≈ nx-2`) while hollowing out high-moment inner flange layers near the clamped root (`x = 1, 2`).
   - By beam theory, bending strain energy scales as $M(x)^2 y^2 \propto (1 - \hat{x})^2 r_\perp^2$, whereas shear stress is constant along $x$ and requires a continuous shear web into the loaded pad.
2. **Wasted Step 1 on all three cases**:
   - Now that Step 0 is already a strong shear-connected structure (`0.1630`, `0.01597`, `0.01140`), Step 1's `swap_frac = 0.060` overshot on every single case (`0.163 -> 0.242`, `0.0160 -> 0.0175`, `0.0114 -> 0.0123`), while every improvement occurred at `swap_frac = 0.010–0.025`.

## Hypothesis
1. **Physics-based `u_bending + u_shear` Step 0 prior**:
   - Model bending priority with quadratic axial decay `(1 - 0.78*x_hat)^2 * r_perp^2` (thick flanges/walls at the clamped root tapering naturally toward the free tip), combined with a span-persistent shear web (`u_shear`, nearly constant along `x`) so top and bottom flanges remain rigidly linked all the way to the loaded pad without wasting volume at unloaded tip corners.
   - For 3D uniaxial `[1]`, also use a leaner central/box shear web weighted so root secondary flanges (`y=1, ny-2` at `x=1..3`) beat low-moment tip side walls.
2. **Smaller initial BESO trust region (`0.032 -> 0.022 -> 0.015 -> 0.010`)**:
   - Eliminates the Step 1 overshoot so all 4 BESO steps productively refine the already-strong Step 0 layout.
