# Transverse reinforcement from incumbent strain energy

At 75% occupancy, accepted exp_009 reduced fifth-proposal 3D compliance from
0.014304796 to 0.014149794 on seed 11 and from 0.014339371 to 0.014190166
on seed 29. Exp_010 reproduced all proposal scores across both cases and
seeds after expanding the 3D swap search. All 20 baseline proposals were
feasible. This motivates changing the ranking signal within the existing
search.

I hypothesize that rewarding additions which close exposed transverse faces
of high-energy incumbent cells will lower best 3D compliance. The previous
3D average gave an addition bordering a single loaded cell the same energy
credit as one bordering several equally loaded cells. The new score sums
credit over occupied, energy-bearing neighbors in the same cross-section.
Each contribution is weighted by the fraction of that neighbor's transverse
domain faces currently exposed. Recomputing exposure after each exchange
reduces credit for repeatedly reinforcing the same cell. The shared-face cut
cost continues to score longitudinal continuity.

Using the existing five proposals per run on seeds 11 and 29, predict that
both 3D best scores fall below the exp_009 values above and that the 3D
openings and both 2D traces reproduce exp_009. Compare matching follow-up
proposals to identify when the changed ranking first affects compliance.
The controller's acceptance test is feasibility on all four runs and a
normalized mean best compliance below 1.3148525330887781 by more than 1e-9.
