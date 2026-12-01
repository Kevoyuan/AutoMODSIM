# Prioritize new local connections in the final 3D exchange

In accepted exp_008, the final 3D proposal at 75% volume lowered compliance
from 0.015828403 to 0.015828086 for seed 11 and from 0.016473987 to
0.016246359 for seed 29. Exp_010's two-cell patches improved seed 11 to
0.015817956 but raised seed 29's final best to 0.016363305. Its normalized
mean increased from 1.5597641324075944 to 1.56210073005311. Earlier
intervention also changed downstream outcomes in exp_009.

Test whether distinguishing newly connected anchor pairs from pairs with
an existing local bypass improves the final 3D proposal. For each candidate
void, weight each pair of remaining original face anchors by the geometric
mean of their smoothed energies. For perpendicular anchors, check for an
occupied diagonal cell that already connects both by faces. Opposing
anchors have no such bypass. Boost the existing receiver gain by up to
25% in proportion to the energy-weighted share of pairs without a bypass.
Recompute the bypass against the current mask after each swap. Keep the
accepted donor costs, swap limit, and pad and connectivity checks.

Use both development cases and seeds 11 and 29 with the same five proposals
per run. Predict 20 feasible proposals, at least one final 3D proposal
beating its exp_008 counterpart, and a normalized mean below
1.5597641324075944 by more than 1e-9. Compare each final 3D proposal and each
run best with exp_008 to identify any tradeoff between seeds. The controller
measures compliance.
