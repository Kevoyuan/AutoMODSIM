# Extend late 2D exchanges into an adjacent section

Exp_010 kept all 20 proposals feasible at 75% volume. Its single-cell
sectional-stiffness exchange improved the final 2D compliance from
0.14297782 to 0.14126583 N·mm for seed 11 and from 0.14300922 to
0.14041913 N·mm for seed 29. Exp_009's larger unconstrained 2D exchange
had raised seed 29's final compliance to 0.15927488 N·mm. This suggests
testing a small extension that places material along the same axial
fiber as the successful first addition.

After choosing the existing stiffness-ranked connected 2D swap at step 4,
try a second swap whose added cell shares an axial face with the first
addition. Protect the first addition and exclude the original donor from
the new additions. Recompute the section centroids, inertias and areas
after the first swap and reuse the entering incumbent's energy signal.
Submit both swaps together if the second has positive incremental proxy
gain and preserves connectivity. Otherwise submit the first swap.

With the existing five proposals per run, test both development cases
and seeds 11 and 29. Predict that all 20 proposals remain feasible and
that at least one final 2D proposal improves on its exp_010 counterpart.
Compare the final 2D compliances and normalized mean best compliance
against exp_010. The acceptance threshold is a reduction greater than
1e-9 from 1.2671950552712676 with feasible results in all four runs.
Steps 0–3 and both 3D runs serve as controls.
