# Rank 3D exchanges by surviving incumbent support

In exp_011 at 75% volume, the final 3D proposal lowered compliance from
0.01602079 to 0.01585562 for seed 11 and from 0.01621123 to 0.01590796
for seed 29. Both final proposals slightly increased stress p95. Exp_012
added a cut bending proxy and reproduced those final compliance values.
These whole-proposal metrics motivate testing the energy-based placement
ranking directly. They do not identify which exchanges caused the changes.

The accepted score credits an addition for its hottest neighbor and its
strongest opposite-face bridge before either supporting cell can be removed.
I hypothesize that scoring each addition using only incumbent neighbors
that survive the exchange will favor material placements supported by the
resulting layout and lower final 3D compliance. Apply this correction in
the step-4-and-later 3D paired search. When ranking the second exchange,
also debit any reward lost by the first addition when the second removal
deletes one of its supporting neighbors. Retain the section and shear
proxies, search width, earlier steps, and 2D scoring.

With five proposals per run on both cases and seeds 11 and 29, predict
20 feasible proposals, a final 3D compliance improvement in at least one
seed over its exp_011 result, and a normalized mean below
1.438109222182716 by more than 1e-9. Compare final compliance and stress
p95 by seed using the controller's measurements.
