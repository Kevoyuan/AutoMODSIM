# Round 2 Hypothesis: Unbiased Solid-Normalized BESO + Tapered Shear-Web Structural Prior

## Diagnosis of Round 1 (`exp_001`, score `2.0418` vs baseline `1.9131`)
1. **Successes**: 100% feasibility on all 6 case/seed pairs, and `multi_load_dev` improved dramatically from `0.01389`/`0.01549` down to `0.01193` at Step 0 via the biaxial hollow-box prior.
2. **Root Cause 1 — Void-Dilution Bug in BESO Sensitivity Filter**: Dividing filtered energy by `gaussian_filter(domain)` instead of `gaussian_filter(best_mask)` diluted sensitivities of thin-walled solid members adjacent to voids by 50–80%. Combined with an aggressive `10%` swap rate at Step 1, BESO pruned load-bearing walls, causing 3×–10× compliance spikes at Step 1 across all cases (`0.44 -> 1.34`, `0.031 -> 0.179`, `0.0119 -> 0.1255`).
3. **Root Cause 2 — Uniaxial Step 0 Prior Lacked Tapered Envelope & Shear Web**: On `cantilever_2d` (`0.440`) and `cantilever_3d` (`0.0312`), rewarding `d_y^2` uniformly along `x` kept unloaded tip corners while hollowing the mid-span shear web, inducing severe Vierendeel bending.

## Mechanical & Algorithmic Hypothesis
1. **Unbiased Solid-Normalized BESO (Steps 1..4)**:
   - Compute solid retention score directly from true element strain energy blended with solid-normalized filtering (`0.70 * e + 0.30 * filter(e)/filter(mask)`), eliminating void dilution so thin load-bearing flanges/walls are never mistakenly pruned.
   - Compute void growth score on the face-adjacent frontier using solid-normalized neighbor energy (`filter(e)/filter(mask)`), reinforcing the highest-strain-energy surfaces.
   - Use a gentler decaying swap schedule (`5.5% -> 4.0% -> 2.5% -> 1.5%`) to avoid step-1 structural collapse and ensure monotonic compliance descent.
2. **Tapered Envelope + I-Beam Shear-Web Prior (Step 0)**:
   - For uniaxial loads (`len(load_axes) == 1`), shape the outer bending envelope as a cantilever equal-strength taper `h_env(x) = max(0.35, sqrt(1 - 0.72 * x))`, penalizing dead-zone tip corners (`|d_y| > h_env(x)`) while prioritizing the inclined chords (`|d_y| <= h_env(x)`) and a centered shear web along the unloaded axis `z` in 3D (forming a tapered I-beam).
   - For biaxial loads (`len(load_axes) >= 2`), preserve the hollow-box cross-section (`d_y^2 + d_z^2`) with gentle root-to-tip moment tapering.

## Expected Outcome
- Eliminate all Step-1 compliance spikes; monotonic improvement from Step 0 to Step 4.
- Major compliance reductions on `cantilever_2d` (< `0.19`) and `cantilever_3d` (< `0.0155`), plus further refinement on `multi_load_dev` (< `0.0119`), driving the overall score well below `1.9131`.
