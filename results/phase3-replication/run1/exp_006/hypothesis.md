# Hypothesis

Connecting disconnected 2D seed regions with paths that minimize the number
of added cells before trimming to the volume cap will improve the starting
layout and leave more of the five-proposal budget for refinement.

In exp_005, both 2D seeds started at 0.77588249 compliance with a 0.75
volume fraction and a 55.28 MPa 95th-percentile stress. The first energy
exchange reduced compliance to 0.25574827 on both seeds. The final bests
were 0.15057378 and 0.14822551 for seeds 11 and 29. The equal-volume
improvement suggests that placement of material in the initial repair is
worth testing. The existing repair starts from the entire domain and
prioritizes preserving sampled cells. The new repair first connects sampled
regions with minimum-added-cell paths, then prioritizes exposed original
cells for deletion. Each deletion preserves pad inclusion and face
connectivity. This aims to retain the sampled layout while making the
material cost of reconnection explicit.

Under the existing controller budget, predict first-proposal 2D compliance
below 0.25574827 on both seeds, 20 feasible proposals, and a normalized mean
best compliance more than 1e-9 below exp_005's 1.3115564420117378. Compare
per-proposal feasibility, occupied fraction, first-proposal compliance,
each case and seed's best compliance, and the normalized mean. Each
prediction fails if its threshold is missed. The 3D proposal sequence is
a control and should reproduce exp_005.
