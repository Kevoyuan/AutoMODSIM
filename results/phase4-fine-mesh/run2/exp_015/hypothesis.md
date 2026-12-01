# Balance section flexibility when repairing early 2D proposals

In accepted exp_008, seed 11's first two 2D repairs scored 1.436503 and
1.426524 at 75% volume. Its subsequent proposals scored 0.262488,
0.224050 and 0.192503. Seed 29's first proposal also scored 1.436503,
and its run best was 0.179447. The existing repair prioritizes sampled
cells and their immediate neighbors. This can leave flexible sections
even when every pad is connected. Recent experiments exp_011 through
exp_014 altered the final 3D exchange without lowering the accepted
normalized mean of 1.5597641324075944.

For an infeasible sample at step 0 or 1 in 2D, start from the pad-bearing
domain component and use the longer grid axis as the span direction.
Estimate section stiffness by summing a squared transverse distance
from the domain component's centerline, normalized by the half-width,
plus a floor of 0.25 per cell. At each deletion, choose the smallest
increase in reciprocal section stiffness among deletions that preserve
pads and face connectivity. Recompute the section sum after every
deletion and retain sampled cells when costs tie. This proxy favors
material farther from the centerline and raises the cost of further
erosion in an already thin section.

Under the existing five-proposal budget on both development cases and
seeds 11 and 29, predict that at least one early 2D repair will beat its
exp_008 counterpart by 50% or more and that the normalized mean will
fall below 1.5597641324075944 by more than 1e-9, with all 20 proposals
feasible. Compare early repair compliance and each run best. An early
gain alone does not satisfy the hypothesis because the changed incumbent
can affect the fourth proposal. The controller measures compliance.
