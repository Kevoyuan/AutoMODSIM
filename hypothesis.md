# Experiment 06: spatially coupled material exchange

Incumbent: edb5a5691713e5fe493a5cbf07face9237303edc (Experiment 05),
score 1.2583924017909056, 20/20 feasible proposals. Existing removal
ranking considers normalized strain energy and the geometric prior but
is independent of the selected addition location. Experiment 03 showed
smaller exchange batches outperform large ones on the development mean.
Hypothesis: modestly favor spatially nearby removals to reduce disruptive
long-distance material transfers and preserve local load paths. Add
0.10 times normalized Manhattan distance to the existing removal cost.
This is a fixed exploratory heuristic, not a physical sensitivity; it may
also discourage beneficial global material redistribution.

Change only removal ranking; preserve accepted dimension-dependent
addition ranking, seed construction, exchange sizes, feasibility checks,
evaluator and fixed development protocol. Keep iff complete equal-proposal
development score improves over incumbent by >1e-9; otherwise discard.
No held-out evidence or private FEM. Interactive AI source revision,
not an unattended authenticated external coding-agent run.
