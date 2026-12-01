# Discount shared energy evidence within a 3D exchange batch

At 75% volume, exp_004 evaluated all 20 proposals. In 3D, seed 29 rose
from 0.01708288 at step 1 to 0.01714083 at step 2. In exp_002, seed 11
rose from 0.01628440 at step 2 to 0.01814382 at step 3. The 3D bests
in exp_004 averaged 0.016011152785, above exp_000's mean of
0.014735196675. Exp_003 broadened the energy neighborhood and was
discarded. Exp_005 penalized loss of inter-section contact during the
initial carve and raised opening compliance on both seeds.

A single occupied cell can supply high energy evidence to several
candidate additions in the same batch. This can spend multiple exchanges
reinforcing one region based on the same measurement. Hypothesis: selecting
additions sequentially and halving the score contribution of each selected
candidate's two strongest occupied face neighbors for subsequent picks
will spread reinforcement across more distinct energy sources and lower
mean best 3D compliance. The 0.5 discount is a heuristic. The initial
carve, exchange sizes, removal scoring and 2D algorithm provide controls.

Test against exp_004 using the existing five proposal slots per case and
seeds 11 and 29. Predict 20 feasible proposals, matching opening 3D
compliance and matching 2D traces. Predict mean best 3D compliance below
0.016011152785 and normalized mean best compliance below
1.3392010094394216. Compare best compliance and the count of incumbent
improvements per 3D seed. Compliance predictions await controller FEM.
