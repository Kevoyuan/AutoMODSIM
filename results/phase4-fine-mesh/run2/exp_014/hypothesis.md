# Look ahead across final 3D interface swaps

In accepted exp_008, the fifth proposal used 75% volume and reduced 3D
compliance from 0.015828403 to 0.015828086 for seed 11 and from 0.016473987
to 0.016246359 for seed 29. Exp_010's two-cell patch reached 0.015817956
for seed 11, while seed 29 finished at 0.016363305 and the normalized mean
rose to 1.56210073005311. Exp_013's adjacency bonus also raised the seed-11
fifth proposal to 0.015843437. These results suggest testing the ordering
of swaps without changing which local geometries receive a bonus.

On the final 3D proposal, keep the incumbent energy proxy and the existing
swap limit. Search up to six alternatives at each depth, maximizing the
sum of positive receiver-minus-donor margins across a connected swap
sequence. The greedy first swap can protect anchors or spend a low-cost
donor that a later exchange needs. A slightly weaker first swap could
therefore allow a better overall sequence. Each intermediate mask obeys
the volume limit, retains every pad, and stays face-connected. The search
uses the energies already supplied by the controller. Cumulative margin
is a ranking proxy, and the controller measures compliance.

Under the existing five-proposal budget on both cases and seeds 11 and 29,
predict 20 feasible proposals, a fifth 3D proposal below the exp_008
counterpart for at least one seed, and a normalized mean below
1.5597641324075944 by more than 1e-9. Compare each final 3D mask and proposal
compliance with exp_008 to distinguish a changed sequence from a changed
evaluated design and to detect a tradeoff between seeds.
