# Bridge-weighted final exchanges in 3D

Replacing the final 3D proposal's 8% exchange with a 2.5% exchange that
favors void cells between energized, opposing solid faces will improve
the normalized development mean below exp_001's 1.6547903943264801 by
more than 1e-9, with a feasible result for every case and seed. At least
one of the four 3D case/seed pairs should improve its best compliance.
Compare using the controller's existing cases, seeds 11 and 29, and
proposal limits. Record final-proposal compliance and feasibility as
well as the retained best for each trace.

In exp_001, the step-4 proposal regressed in all four 3D traces at 75%
volume. For cantilever_3d seed 29 it rose from 0.016116 to 0.018794.
For multi_load_dev seed 11, both load compliances increased, from
0.009515 and 0.013227 to 0.010296 and 0.014264. Meanwhile, both 2D
traces improved in step 4. Both 3D cantilever incumbents also leave
room for improvement relative to exp_000's best observed cantilever
compliance of 0.015950 (seed 11).

The new ranking combines the maximum and mean energy of surviving
face neighbors with a bonus equal to the weaker energy of the strongest
opposing pair. The bonus tests whether reconnecting two locally loaded
regions is a better final refinement than extending a single hotspot.
Recompute the ranking after each exchange because trimming can remove
a candidate's supporting faces. The smaller exchange limits how much
of the incumbent is disturbed. This trial tests the ranking and batch
size together. Earlier proposals and the 2D search retain their original
ranking and batch sizes.
