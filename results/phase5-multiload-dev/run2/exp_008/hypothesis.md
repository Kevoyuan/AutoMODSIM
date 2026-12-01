# Close energized corners in the final 2D exchange

At the existing development proposal limits and seeds 11 and 29, adding
a square-completion bonus in the final 2D exchange will improve retained
best compliance in at least one 2D trace and reduce the normalized
development mean from exp_004's 1.6261159762484219 by more than 1e-9.
Every case and seed must yield a feasible best.

At 75% volume, exp_004's 2D final exchange improved compliance from
0.1780461 to 0.1670586 for seed 11 and from 0.1779382 to 0.1769312 for
seed 29. The narrower gain for seed 29 motivates testing whether the
receiver ranking can make better use of the final exchange. The discarded trials exp_003 and exp_005 through exp_007 all targeted
3D proposals. In exp_007
a path-shortening bonus improved both 3D cantilever step-3 proposals
but increased the normalized mean to 1.6396841430124376.

For each eligible final 2D receiver, find any 2-by-2 square whose other
three cells belong to the surviving measured incumbent. Add the
largest minimum normalized log energy of such a triple to the hottest
surviving face-neighbor score. Completing the square gives the two
face neighbors a second local route. Update the score as donors are
removed. Keep the 8% exchange size and existing connectivity, pad,
volume, donor and geometry rules. Compare final 2D proposal compliance,
retained best compliance, feasibility and normalized mean with exp_004
through the controller.
