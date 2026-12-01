# Straight bridges in the final 3D exchange

Adding an opposite-face energy bonus to step-4 void rankings in volumetric
domains will improve the step-4 proposal over exp_003 in at least two of the
four volumetric runs and reduce normalized mean best compliance from
1.7394575332074138 by more than 1e-9, with feasible results for all six runs.
Test on the same development cases and seeds 11 and 29 with five proposals
per run.

All 30 exp_003 proposals were feasible at 75% volume. Step 4 improved both
2D incumbents, from 0.155709 to 0.154667 and from 0.152673 to 0.150377. In
cantilever_3d seed 29 it raised compliance from 0.016151807 to 0.016179047.
In multi_load_dev seed 29 it raised mean compliance from 0.014346842 to
0.014477595 as the second load's compliance rose from 0.018616256 to
0.018882979. Reserving ranked contacts in exp_004 produced identical proposal
compliances. These results motivate testing addition placement in 3D.

The current second-highest-neighbor term scores a corner pair and an
opposite-face pair equally at the same energies. A void with stressed solid
on opposite faces offers a candidate one-cell straight connection. For each
axis, take the lower of the two occupied neighbor energies, with missing or
unmeasured neighbors contributing zero. Add half the largest axis value to
the existing addition score. Recompute it after each swap. Keep the existing
exchange size, removal rule, steps 0 through 3, and 2D rankings. The bridge
score uses cell energies as a geometric proxy for load transfer.

Compare step-4 compliance, per-load compliance for multi_load_dev, final
best compliance, and geometry rejections against exp_003. The controller's
existing aggregate acceptance rule determines retention.
