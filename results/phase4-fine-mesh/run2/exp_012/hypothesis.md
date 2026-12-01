# Protect locally connected load paths in the final 3D exchange

At 75% volume, exp_008's final 3D proposal reduced seed 11 compliance
from 0.015828403 to 0.015828086 and seed 29 from 0.016473987 to
0.016246359. The two-cell receiver patches in exp_010 improved seed 11
to 0.015817956 but yielded a worse seed 29 run best of 0.016363305.
The receiver-side bypass bonus in exp_011 gave the same run bests as
exp_008. Test whether donor selection limits further improvement.

At step 4 in 3D, double the existing removal cost if deleting a donor
would separate its current occupied face neighbors in the graph of
two-face detours around it. Join two neighbors in this graph when they
share an occupied face neighbor other than the donor. Recheck occupancy
after each swap. A donor can pass the global connectivity check while
its neighbors have to take a longer route around the deletion. The cost
penalty tests whether preserving short local paths improves compliance.
Use the existing receiver ranking, swap count and global feasibility
checks.

With five proposals per run on both development cases and seeds 11 and
29, predict 20 feasible proposals, a final 3D proposal beating its
exp_008 counterpart for at least one seed, and a normalized mean below
1.5597641324075944 by more than 1e-9. Compare final 3D proposal scores and
run bests for both seeds to detect a tradeoff. The controller measures
compliance.
