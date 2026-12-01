# Hypothesis

Replacing the step-3 restart on the 2D development cantilever with one
strain-energy-ranked cell swap will improve final best compliance for at least
one 2D seed and lower normalized mean best compliance by more than 1e-9 from
exp_005's 1.4140063266001999. Test both development cases with seeds 11 and 29
using the existing proposal limits. Require a feasible best result in all four
runs. Compare step 3 directly with its incoming incumbent as a diagnostic and
include any downstream change to step 4 in the final comparison.

In exp_005, all 20 proposals were feasible at 75% volume. The 2D restart scored
0.170267434 and 0.163973693 against incoming best scores of 0.158682145 and
0.157514665 for seeds 11 and 29, respectively. Energy exchanges had already
improved the initial 0.166570250 in both runs. The 3D step-3 bridge produced
both 3D best scores, and the step-4 changes in exp_006 through exp_010 did not
improve either 3D incumbent.

Rank pairs by the mean normalized energy of the addition's surviving occupied
neighbors, less donor energy, plus the change in the existing geometric prior.
Use the highest positive-gain pair that preserves pads, face connectivity and
the last occupied axial face across each span cut. A single swap limits the
volume of material moved on the strength of the local energy estimate. The cut
constraint protects a spanwise connection even when a donor has low energy.
