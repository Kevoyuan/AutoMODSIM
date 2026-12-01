# Reinforce loaded corners with small matched exchanges

In exp_004, step 3 improved 3D seed 11 from 0.01595027 to 0.01582840.
For 2D seeds 11 and 29 and 3D seed 29, step 3 scored 0.43989587,
0.22870217, and 0.02195211, respectively, above the preceding bests
of 0.26248803, 0.19250302, and 0.01724016. Those three scores match the
original sampled proposals in exp_000. Exp_005 improved three of the
five repaired proposals relative to exp_004, yet all four run bests
stayed the same.

At step 3, when the existing opposing-face exchange produces no change,
try filling voids supported by at least two occupied faces, including
perpendicular faces. Rank each void by the geometric mean of its two
highest compressed support energies. Add up to 2.5% of the target cell
count, rounded with a minimum of one. When at the volume cap, match each
addition to a lower-weight boundary donor. Preserve pads and supporting
cells and verify face connectivity after each swap. This tests whether
thickening loaded corners with small changes to the incumbent improves
compliance. Neighbor energy serves as a ranking heuristic for voids.

With five proposals per run on both development cases and seeds 11 and 29,
predict 20 feasible proposals, at least one proposal marked
`supported_exchange` that improves on its preceding incumbent, and a
controller-normalized mean below 1.611633364325373 by more than 1e-9.
Compare final bests with exp_004's 0.19250302 for both 2D seeds,
0.01582840 for 3D seed 11, and 0.01724016 for 3D seed 29.
If no supported exchange runs, the mechanism prediction fails.
