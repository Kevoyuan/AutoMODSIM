# Joint ranking of planar bending-fiber swaps

Under the existing five-proposal limit, jointly ranking planar single-cell
swaps on steps 2–4 will produce a best compliance below 0.16728294558123408
for at least one 2D cantilever seed. The normalized development mean should
fall by more than 1e-9 from exp_005's 1.5957711187014814, with feasible results
for all six runs and zero disconnected proposals.

Both 2D seeds in exp_005 improved from 0.176702747 to 0.167282946 on step 1,
then scored 0.168380524, 0.167561960 and 0.168944001. At step 4, stress p95
fell from the incumbent's 23.6126 MPa to 22.7588 MPa while compliance rose at
the same 75% volume fraction. Exp_003 reached 0.166935617 on step 3 in both
2D runs, so the step-1 incumbent has room for improvement. Exp_005's bridge
improved the 3D cantilever from 0.015684902 to 0.015624340 in both seeds,
motivating a change limited to planar refinement after step 1.

Score each feasible addition/removal pair using the surviving neighboring
cell energies, with extra weight on contacts along the beam span. The
hypothesis is that these contacts better indicate continuation of a bending
fiber, and that scoring them after removal avoids crediting material that
the swap deletes. Subtract the removal cost based on incumbent energy,
geometry and load-path continuity. While the incumbent is unchanged, try
the best feasible swap at a different addition site on each proposal.

Compare per-proposal 2D compliance and feasibility against exp_005 for seeds
11 and 29. Apply the aggregate acceptance rule to the six retained best
scores and check the other case traces against exp_005.
