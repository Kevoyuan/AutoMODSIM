# Account for axial face overlap in the final 2D exchange

At 75% volume, exp_010's final single-cell exchange reduced 2D compliance
from 0.14297782 to 0.14126583 N·mm for seed 11 and from 0.14300922 to
0.14041913 N·mm for seed 29. The corresponding stress p95 rose from
20.814 to 20.905 MPa and from 20.043 to 20.160 MPa. Exp_011 reproduced
those results when it attempted an additional axial swap. In 3D, exp_012
made axial overlap stiffness the primary ranking term and both final
proposals rose to 0.01420876 N·mm from their 0.01411319 N·mm incumbents.

Test whether preserving axial face overlap as a secondary term improves
the final 2D single-cell exchange. Two adjacent sections can each have
good bending inertia while sharing few occupied faces for load transfer.
Add the reduction in a penalty of 0.10 times section height divided by
the number of shared occupied rows (floored at 0.5) to the existing
sectional flexibility and energy gain. Recompute each affected interface
once using the combined addition and removal. Retain the connectivity
check and equal-volume exchange.

With the same five proposals per run on both development cases and seeds
11 and 29, predict all 20 proposals remain feasible and at least one final
2D proposal beats its exp_010 counterpart. Compare normalized mean best
compliance to 1.2671950552712676 and apply the controller's improvement
threshold of greater than 1e-9 with feasible results in all four runs.
The first four proposals and both 3D runs are controls.
