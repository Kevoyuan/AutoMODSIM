# Protect spanwise bending stiffness during energy-guided exchanges

At 75% volume, exp_001's step-2 2D proposal increased compliance from
0.172625 to 0.248387 for seed 29. Exp_002's spatial filtering and smaller
batches pushed both 2D step-2 proposals from 0.186709 to 0.276127 and raised
95th-percentile stress from 24.070 to 29.824 MPa. Exp_002 improved the 3D
seed-29 best from 0.016236 to 0.015997, while its normalized mean rose from
1.475043559 to 1.546827654. These measurements motivate testing whether
protecting section stiffness reduces the 2D regressions. The metrics alone
do not establish which cells caused them.

Preserve the accepted initial carve and first refinement. From step 2,
keep the incumbent-energy addition ranking and exchange sizes. After each
tentative addition, re-rank occupied removal candidates using the existing
score plus a penalty proportional to the increase in squared cantilever
moment divided by the section's centroidal second moment of area. Normalize
the increase by the mean section cost of the incumbent. Update section
moments after each accepted exchange, so an addition can offset the effect
of a removal in the same section. This beam proxy uses unit cell geometry and takes
axis 1 as the section depth for bending under the transverse load. The connectivity and mandatory-pad checks still govern
each exchange.

On the same five proposals per run, predict 20 feasible proposals and a
normalized mean below 1.4750435591349589 by more than 1e-9. As a secondary
test, predict the worst 2D step-2 increase over the preceding incumbent
will be smaller than exp_001's 43.9%. Compare best compliance to
0.16717878767410188 for both 2D seeds, 0.015930683080121435 for 3D seed 11
and 0.016235604098185114 for 3D seed 29. The controller measures compliance
and applies the existing acceptance rule.
