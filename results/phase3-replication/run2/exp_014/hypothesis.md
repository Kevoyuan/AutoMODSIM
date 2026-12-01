# Joint ranking for the final 2D exchange

At 75% volume, exp_010's final single-cell exchange reduced compliance from
0.14297782 to 0.14126583 N·mm for seed 11 and from 0.14300922 to 0.14041913
N·mm for seed 29. Exp_011 reproduced both final values when it searched for
a second addition on the first addition's axial fiber. Exp_009's larger
exchange had raised seed 29's final compliance to 0.15927488 N·mm. These
results motivate testing a two-cell move whose additions can reinforce
different sections and whose donors are evaluated together.

At step 4, expand the eight highest-ranked connected single-cell exchanges
using any second frontier addition and any other non-pad incumbent donor.
Evaluate each pair relative to the entering incumbent, recomputing the
centroid, inertia and area of every affected section from the combined
edits. Keep the existing energy term fixed to the entering incumbent.
Submit a connected two-cell exchange only if its proxy gain exceeds the
best connected single-cell gain. Both exchanges preserve occupied volume.

With five proposals per run on both development cases and seeds 11 and 29,
predict all 20 proposals remain feasible and at least one final 2D
compliance improves on its exp_010 counterpart. Test whether normalized
mean best compliance falls below 1.2671950552712676 by more than 1e-9,
with feasible results in all four runs. Steps 0–3 and both 3D runs serve as
controls. Use controller compliance to evaluate the prediction.
