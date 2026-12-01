# Two-exchange lookahead for final 2D refinement

At 75% volume, exp_003's step-4 proposal increased compliance from
0.16150134 to 0.17071998 in both 2D runs. The single loaded-bridge
exchange in exp_006 and the axial face leverage exchange in exp_008
both reached 0.16187951, within 0.24% of the incumbent. I hypothesize
that two coordinated exchanges can improve on the incumbent by allowing
the first addition to expose an adjacent placement for the second
exchange, with bending costs recomputed on the intermediate geometry.

At step 4 and later in 2D, retain the eight highest-ranked feasible
first exchanges and find the best feasible second exchange from each
intermediate layout. Rank exchanges by incumbent energy, geometric
priority, opposite-face bridge support, and net normalized section
bending cost. Recompute vacancy adjacency and section costs after the
first move and exclude its two cells from the second move. Submit the
pair with the lowest summed cost, using the best single exchange if
no pair is feasible. Retain the accepted path for earlier steps and 3D,
where exp_003's final batch improved seed 29 from 0.01621123 to 0.01596385.

With the same five proposals per run for both development cases and
seeds 11 and 29, predict 20 feasible proposals, at least one final 2D
compliance below 0.16150134092585297, and a normalized mean below
1.444872855971495 by more than 1e-9. The controller measures compliance
and applies the existing acceptance rule.
