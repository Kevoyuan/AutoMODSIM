# Extrapolate strain energy across solid faces in late 3D exchanges

Under the existing five-proposal limit and seeds 11 and 29, predict that
directional energy extrapolation in the final volumetric exchange will beat
exp_003's step-4 compliance in at least two of the four volumetric runs and
beat the step-3 incumbent in at least one of the two volumetric seed-29 runs.
Predict a feasible best result in all six runs and a normalized mean best
compliance below 1.7394575332074138 by more than 1e-9.

In exp_003, all 30 proposals were feasible at 75% volume. Its last proposal
improved both 2D incumbents but raised cantilever_3d seed 29 compliance from
0.016151807 to 0.016179047. For multi_load_dev seed 29 it raised mean
compliance from 0.014346842 to 0.014477595 as the second load rose from
0.018616256 to 0.018882979. The subsequent contact-locking, opposite-face,
removal-spacing, and detour experiments yielded no aggregate improvement.
Those trials motivate looking for reinforcement along an existing stressed
surface, where energy can increase toward the void even with a single contact.

For each candidate void in the final 3D exchange, sample the adjacent occupied
cell and the next occupied cell inward along the same axis. Extrapolate half
the difference in log-scaled energy, limiting the difference to the adjacent
cell's energy in either direction. Take the maximum extrapolation over valid
faces and blend it at 60% with the existing addition ranking. Connectivity-
checked volume reclamation uses the existing rule. Proposals before step 4
and the 2D schedule follow exp_003.

Use the controller to compare feasibility, step-4 compliance, and per-run
best compliance against exp_003 at identical limits. For multi_load_dev,
also record each load's compliance to see whether a mean reduction reflects
an improvement on the second load. The extrapolation is a ranking proxy
whose effect on compliance must be measured by the controller.
