# Shorten occupied paths in the third 3D exchange

At the existing development proposal limits and seeds 11 and 29, adding a
path-shortening bonus to the step-3 receiver score will improve step-3
compliance in at least one of the two 3D cantilever traces and lower the
normalized development mean from exp_004's 1.6261159762484219 by more
than 1e-9. Every case and seed must yield a feasible best.

At 75% volume in exp_004, step 3 regressed from 0.01677021 to
0.01693066 for the 3D cantilever at seed 11 and from 0.01701357 to
0.01713572 at seed 29. Both multi-load traces improved at step 3,
so compare their retained bests for regressions as well. The final
bridge-weighted proposal improved the incumbent in all four 3D traces.
The two subsequent experiments changed step 2 without improving any
retained best.

In step 3, a void cell earns a bonus if two surviving incumbent face
neighbors lack a shared surviving incumbent neighbor. Filling the cell
would give that pair a two-edge route. The bonus is the largest weaker
endpoint energy over qualifying pairs, using the existing normalized log
energy. This can reward a path around a corner as well as a straight
bridge. Add the bonus to the existing hottest-neighbor score and geometry
term, recompute it after each exchange, and retain the 4% exchange size
and the existing donor ranking. Path length is a geometric proxy for
where a shorter load path may help. Compare step-3 compliance, retained
best compliance, feasibility, and normalized mean through the controller.
