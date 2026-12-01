# Hypothesis

Jointly ranking 2D addition and removal pairs at step 4 by their net effect on
section bending stiffness will lower best compliance on at least one of
development seeds 11 and 29. With five proposals per case and seed, I predict
20 feasible proposals and a normalized mean best compliance more than 1e-9
below exp_014's 1.2946216659034202.

In exp_014, the step-4 section-weighted exchange reduced compliance from
0.15465040 to 0.14687880 on seed 11 and from 0.15420305 to 0.14524788 on seed 29
at 75% volume. Its separate addition and removal scores use the entering
section geometry for the entire batch. An addition and removal in the same
section can shift its centroid together, so those separate scores can misrank
the pair. The new exchange scores the net change in inverse second moment for
each affected section, weighted by its measured energy, and updates the
section geometry after each accepted swap. It retains the incumbent-derived
local energy terms. Compare the seed-level best scores against 0.14687880 and
0.14524788, and use the controller's aggregate to judge the prediction.
