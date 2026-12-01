# Hypothesis

Adding cross-section bending leverage to the final 2D energy-guided exchange
will lower best compliance on at least one development seed while matching
or improving the best on the other. Under the existing five proposals per
case and seed (11 and 29), I predict 20 feasible proposals and a normalized
mean best compliance improvement greater than 1e-9 from exp_011's
1.3100162446321573.

In exp_011, the final 2D proposal reduced compliance from 0.15465040 to
0.15057378 on seed 11 and from 0.15420305 to 0.14822551 on seed 29. Both
stayed at 75% occupancy. The seed 11 proposal also increased 95th-percentile
stress from 20.99 to 22.30 MPa. In exp_009, updating face-contact priorities
improved seed 29 to 0.14560138, but seed 11 retained its entering best of
0.15465040. Local contact counts omit how far a cell lies from its section's
centroid, which determines its contribution to the section's second moment
of area.

The final 2D proposal estimates each addition's moment gain and each donor's
moment loss from the incumbent section, including the centroid shift. It
ranks additions higher and makes donors harder to remove as their relative
moment change grows, alongside the existing strain-energy priorities.
The existing swap budget and connectivity checks still apply.

Compare final-proposal compliance, best compliance, feasibility, and
occupied fraction against exp_011. Check the first four 2D proposals and all
3D proposals against the same reference traces as controls.
