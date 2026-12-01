# Preserve energized corners during the final 2D exchange

At the existing development proposal limits and seeds 11 and 29, preserving
the three occupied cells that earn a receiver its square-completion bonus
will lower final-proposal compliance in at least one 2D trace and reduce
the normalized development mean below exp_008's 1.6218547557555212 by
more than 1e-9, with a feasible result on every case and seed.

In the development traces, exp_008's final 2D proposals improved on step 3
for both seeds, from 0.1780461 to 0.1689080 for seed 11 and from 0.1779382
to 0.1723113 for seed 29. Exp_004 finished at 0.1670586 and 0.1769312,
respectively. The corner bonus helped seed 29 relative to exp_004, while
seed 11's final proposal had higher compliance. The accepted algorithm
scores a receiver using the weakest energy in its strongest occupied
three-cell corner, but connectivity pruning can remove a member of that
corner during the same exchange or a later exchange in the proposal.
The traces do not establish whether that happened.

Keep the accepted receiver score and exchange budget. When a receiver
earns a positive corner bonus, protect its three supporting cells during
pruning and carry that protection through the remaining exchanges in
the same proposal. If pruning cannot make room, skip that receiver.
The controller's unchanged development comparison tests whether
preserving these squares is worth the reduced choice of donor cells.
