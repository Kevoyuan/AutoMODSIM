# Protect axial face overlap in late exchanges

At 75% volume, exp_003's step-4 proposal raised compliance from 0.16150134
to 0.17071998 in both 2D runs and from 0.01602079 to 0.01667461 in 3D seed
11. It improved 3D seed 29 from 0.01621123 to 0.01596385. Exp_004's joint
ranking by section inertia reproduced the three regressions and reached
0.01604085 in 3D seed 29. Section inertia measures material within each
station. A narrow overlap between adjacent stations can still concentrate
load transfer even when both stations have high inertia. The recorded
metrics motivate testing this mechanism.

Starting at step 4, add a removal penalty based on the increase in
`1 / (1 + n)` across the axial cuts affected by a deletion, where `n` is
the occupied face count across a cut. Normalize by the mean cost across
occupied cuts in the incumbent and weight the penalty by 0.35. Apply it
after each tentative addition and update the counts as exchanges proceed.
This favors preserving material at narrow cuts and lets an addition across
the same cut compensate for a removal. Keep the earlier proposals, addition
ranking and batch sizes from exp_003.

With the same five proposals per run on both development cases and seeds
11 and 29, predict 20 feasible proposals and a normalized mean below
1.444872855971495 by more than 1e-9. As a secondary check, predict that the
worst step-4 regression relative to its preceding incumbent falls below
exp_003's 5.71%. Compare the four best compliances against 0.16150134 for
both 2D seeds, 0.01602079 for 3D seed 11, and 0.01596385 for 3D seed 29.
The controller measures compliance and applies the existing acceptance rule.
