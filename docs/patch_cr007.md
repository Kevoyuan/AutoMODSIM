# CR-007: 2D volume-constrained projection

Preserve the density-ranked Dijkstra path when it fits. If it exceeds the budget, choose a deterministic maximum-priority straight axial row, which uses the minimum number of interior cells in a rectangular domain. Reject infeasible discrete budgets before path search. Test the 5-by-3 counterexample, an infeasible 8-cell budget and minimum-budget rectangular grids. No FEM or archived evidence changes; replay previous OAT results at their original revision.
