# Connectivity-preserving pruning and strain-energy exchanges

Exp_000 lost five of 20 proposals to disconnected solids, including two per
2D seed and one for 3D seed 29. Feasible proposals at the same 0.75 volume
fraction also varied substantially in compliance. For example, 2D seed 11
ranged from 0.192503 to 0.439896, and 3D seed 11 ranged from 0.015950 to
0.037099.

Starting from connected material, prune cells with low bending leverage while
preserving pad connectivity and favoring a central web in 3D. Use two web
weights across the five proposals. Once the controller supplies a best mask and
cell energies, try exchanging low-priority, low-energy solid cells for adjacent
void cells near higher-energy material. The exchanges test whether reinforcing
the neighborhood of a loaded path lowers compliance at fixed volume. Neighbor
energy is a ranking heuristic for void cells.

Under the same five proposals per case and seed, predict 20 feasible proposals
and a controller-normalized mean below 1.6142991568812968 by more than 1e-9.
Compare each run's best compliance against exp_000 (0.192503024 for both 2D
seeds, 0.015950268 for 3D seed 11, and 0.017240158 for 3D seed 29). A
feasibility gain alone does not meet the compliance prediction.
