# Preserve stressed contacts during the final exchange

Under the existing five-proposal limit and seeds 11 and 29, reserving the
measured contacts used to rank late additions will improve step-4 compliance
over exp_003 in at least one of the two runs where the late exchange lost to
the incumbent. It will lower normalized mean best compliance from
1.7394575332074138 by more than 1e-9 and yield a feasible result in every run.

In exp_003, all proposals were feasible at 75% volume. Step 4 improved both
2D runs and the seed-11 runs in 3D and multi-load. For cantilever_3d seed 29,
it raised compliance from 0.016151807 to 0.016179047. For multi_load_dev
seed 29, it raised mean compliance from 0.014346842 to 0.014477595 as the
second load rose from 0.018616256 to 0.018882979. The existing ranker values
two stressed face contacts, but connected trimming can remove either
contact in the same proposal. The compliance traces motivate testing that
mechanism, though they do not establish which cells were removed.

Keep steps 0 through 3 and the final exchange size and ranking. For each
late addition, reserve its two highest positive-energy occupied face
neighbors, or all such neighbors if there are fewer than two. Retain those
cells, the new cell, and all prior reservations for the rest of the proposal.
If connected trimming cannot finance the addition, try the next ranked void.
Compare step-4 compliance and per-load compliance where available, final
best compliance across all six runs, and geometry rejection counts against
exp_003 under the unchanged controller protocol.
