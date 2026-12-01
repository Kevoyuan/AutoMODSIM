# Reinforce long solid detours in the final 3D exchange

With the existing five proposals per run and seeds 11 and 29, favoring
additions that shorten paths between stressed contacts will improve step-4
compliance over exp_003 in at least two of the four volumetric runs. At least
one of those improvements will beat the corresponding seed-29 incumbent.
Across all six runs, predict a feasible result in each run and a normalized
mean best compliance below 1.7394575332074138 by more than 1e-9.

All 30 exp_003 proposals were feasible at 75% volume. Its final proposal
raised cantilever_3d seed 29 compliance from 0.016151807 to 0.016179047 and
multi_load_dev seed 29 mean compliance from 0.014346842 to 0.014477595. In the
latter run the second load rose from 0.018616256 to 0.018882979. The straight
opposite-face bonus in exp_005 raised the cantilever_3d seed 29 final proposal
further to 0.016221451. Both 2D seeds improved at step 4 in exp_003. These
metrics motivate testing whether the existing route between contacts is a
better ranking signal than contact orientation. The traces contain no
spatial measurements of those routes.

In each final 3D swap, inspect the two highest positive-energy solid face
neighbors of each eligible void. Search up to four face steps through the
current solid between those contacts. If the search cannot reach the second
contact, add half its normalized energy to the existing addition score.
Filling that void would give the pair a two-step solid path. Recompute the
bonus after each swap. Keep the existing swap count, connected removal rule,
steps 0 through 3, and 2D behavior.

Compare step-4 compliance, multi-load compliance by load, final best
compliance, and geometry rejections against exp_003. The route length is a
geometric proxy whose effect on compliance is for the controller to measure.
