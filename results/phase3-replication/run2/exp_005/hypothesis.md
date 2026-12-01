# Section-aware exchanges for late 2D refinement

In accepted exp_003, all 20 proposals were feasible at 75% volume. The final
2D proposal improved seed 11 from 0.14297782 to 0.14151467 N·mm, but raised
seed 29 from 0.14300922 to 0.15927488 N·mm, an 11.4% regression. Exp_004
reduced the final 3D regressions to about 0.28% for both seeds and left the
aggregate best score unchanged. This iteration tests the final 2D exchange.

Starting at step 4, evaluate each frontier addition and non-pad removal
jointly. Across each spanwise cut, count the faces that remain shared by
occupied cells on both sides. Score bending using the inverse centroidal
second moment of those faces weighted by squared distance to the loaded end,
and score shear using inverse face count. Use unit cell dimensions in this
surrogate and an incumbent-energy term to favor material near loaded cells
and retain energetic donors. Apply up to 4% of the target as individually
connected, volume-neutral exchanges and recompute the affected section scores
after each accepted exchange. Initialization, early 2D swaps, and the 3D
proposal path follow exp_003.

The hypothesis is that evaluating the net change in shared faces will reduce
late regressions caused by swaps that weaken one cross-section while adding
material elsewhere. Run both development cases with seeds 11 and 29 under the
original proposal limits. Predict all 20 proposals are feasible, the seed-29
final 2D proposal improves on its entering incumbent of 0.143009223096981
N·mm, and the normalized mean best compliance beats 1.2738852424783464 by
more than 1e-9. Compare each final 2D proposal with its entering incumbent and
with the matching exp_003 proposal. The controller supplies the compliance
measurements.
