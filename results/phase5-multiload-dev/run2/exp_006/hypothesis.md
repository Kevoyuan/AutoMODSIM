# Smooth incumbent energy before the step-2 3D exchange

On the existing development cases and seeds 11 and 29, smoothing the
incumbent energy before the step-2 3D exchange will improve step-2
compliance in at least two of the four 3D traces relative to exp_004.
At least one 3D trace should improve its retained best, and the normalized
development mean should fall below 1.6261159762484219 by more than 1e-9,
with a feasible best for every case and seed at the existing proposal limits.

At 75% volume in exp_004, step 2 regressed against step 1 in all four 3D
traces. Cantilever seed 11 rose from 0.01677021 to 0.01744193, and
multi-load seed 29 rose from 0.01143580 to 0.01168919. Completing parallel
edges in exp_005 changed the step-2 proposal compliances but left all
retained bests and the normalized mean at their exp_004 values. This trial
tests whether local averaging gives a better energy signal for the exchange
than the individual measured cell values used in exp_004.

At step 2 in 3D, replace each occupied cell's normalized log energy with
an equal blend of its own value and the mean of its occupied face neighbors.
Use one simultaneous pass on the measured incumbent and apply the result
to both receiver and donor priorities. This lowers the influence of isolated
peaks and raises the priority of low-energy material next to energized
material. The exchange retains its 4% size, geometry weight and feasibility
checks. Compare step-2 compliance, proposal feasibility, retained best
compliance and normalized mean through the controller. Smoothing is a
ranking heuristic whose effect on compliance must be measured.
