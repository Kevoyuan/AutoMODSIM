# Rank final 3D swaps by net interface benefit

In exp_007, the fifth 3D proposal improved seed 29 from 0.016473987 to
0.016246359, but seed 11 scored 0.015877250 against its incumbent of
0.015828403. Both runs had full feasibility. The fifth 2D proposal supplied
seed 11's best of 0.192503024, so the intervention is limited to the fifth
3D proposal.

Hypothesis: choosing the feasible swap with the largest estimated reinforcement
gain minus removal cost will lower the normalized mean below exp_007's
1.5597710708571528 by more than 1e-9. In particular, test whether seed 11's
fifth proposal beats its 0.015828403 incumbent and whether seed 29 retains or
improves its run best of 0.016246359.

Use the incumbent's smoothed strain energies to score a void by the sum of its
remaining original face supports divided by the square root of their count.
Require at least two such supports. Charge a donor for its energy, current face
degree, and original faces already lost to earlier swaps. This favors trimming
protrusions and discourages adjacent removals that could form a notch.
Recompute the feasible pair ranking after each swap, preserve receiver supports
and pads, and keep the existing two-percent exchange limit.

Use the controller's same proposal limits on both development cases and seeds
11 and 29. Compare fifth-proposal compliance in 3D, all four run bests,
feasibility, and the normalized mean against exp_007. The controller supplies
the compliance measurements.
