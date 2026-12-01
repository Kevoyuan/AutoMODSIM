# Rank final 2D swaps by axial face bending leverage

In exp_003 the final proposal raised compliance from 0.16150134 to
0.17071998 in both 2D runs at 75% volume. Exp_005's penalty based on the
number of occupied axial faces raised final compliance to 0.18145305 and
95th-percentile stress from 22.74 to 24.55 MPa compared with exp_003.
Exp_006's single loaded-bridge swap came closer to the 2D incumbent at
0.16187951. In 3D seed 29 the accepted final batch improved compliance
from 0.01621123 to 0.01596385, while exp_006 reached 0.01601194.

I hypothesize that a single final 2D swap that maintains face overlap
farther from each cut's centroid will improve compliance. Material can
have bending leverage within a section while lacking a matching axial
face in the adjacent section. For steps 4 and later in 2D, rank all
boundary additions paired with non-pad removals using the incumbent
energy and geometry scores plus 0.35 times the normalized net change
in axial cut cost. Each cut cost is the squared cantilever moment divided
by the centroidal second moment of the occupied face overlap, with one
cell's intrinsic inertia added to regularize the denominator. Normalize
by the mean incumbent cut cost. Apply both edits before scoring each
affected cut and choose the first face-connected candidate in rank order.
Use exp_003 for the first four proposals and for 3D.

With the same five proposals per run on both development cases and seeds
11 and 29, predict 20 feasible proposals and a normalized mean below
1.444872855971495 by more than 1e-9. Predict that at least one final 2D
proposal beats 0.16150134092585297 and that the worst final 2D compliance
increase relative to its incumbent is below 5.71%. Compare the two 3D
run bests against 0.0160207941086628 and 0.015963847348486996 respectively.
This tests the combined ranking and move-size change. The controller
measures compliance and applies the existing acceptance rule.
