# Disperse removals during the final 3D exchange

Adding a local penalty for repeated deletions in the final 3D exchange will
improve step-4 compliance over exp_003 in at least two of the four volumetric
runs, including at least one seed-29 run. Across all six development runs,
predict a feasible best result in each run and a normalized mean best
compliance below 1.7394575332074138 by more than 1e-9.

In exp_003, all 30 proposals were feasible at 75% volume. The final exchange
raised cantilever_3d seed 29 compliance from 0.016151807 to 0.016179047 and
multi_load_dev seed 29 mean compliance from 0.014346842 to 0.014477595,
with the second load rising from 0.018616256 to 0.018882979. Reserving the
contacts used to rank additions in exp_004 produced identical compliance
traces, and the straight-bridge bonus in exp_005 raised the cantilever_3d
seed 29 final proposal to 0.016221451. Both 2D seeds benefited from the
exp_003 final exchange, so this test isolates the volumetric refinement.

At each paired swap in the final 3D exchange, add 0.35 to a cell's removal
cost for each face-adjacent incumbent cell already removed in that proposal.
Each swap still uses the incumbent's measured energy. Face connectivity
permits several neighboring deletions that thin a local load path, so the
penalty tests whether spreading deletions helps while the energies are
stale. The traces give no spatial evidence of clustered deletions. The
first swap has zero penalty, and subsequent swaps can still delete adjacent
cells when the other removal costs favor doing so.

Compare final-proposal compliance, multi-load compliance by load, final
best compliance and geometry rejections against exp_003 on the same
development cases and seeds 11 and 29 with five proposals per run.
