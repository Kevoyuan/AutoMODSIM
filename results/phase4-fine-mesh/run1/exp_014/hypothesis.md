# Diversify removal sites in the final 3D exchange search

At 75% volume, exp_011's step-4 proposal reduced 3D compliance from
0.01602079 to 0.01585562 for seed 11 and from 0.01621123 to 0.01590796
for seed 29. Stress p95 rose from 4.4476 to 4.4704 MPa and from 4.4288
to 4.4552 MPa, respectively. Exp_012 and exp_013 changed the scoring terms
and reproduced the recorded final metrics. These proposal measurements
motivate testing search coverage and cannot identify the effect of any
individual exchange.

I hypothesize that including first exchanges with distinct removal sites
will improve final 3D compliance for at least one seed. Two first moves
can fill the same vacancy while leaving different axial faces and different
paths available for the second exchange. Starting at step 4, take the
union of the eight highest-ranked connected first moves with distinct
addition sites and the eight with distinct removal sites. Evaluate the
best connected second exchange from each intermediate layout and select
the pair with the lowest existing summed score. The added search uses
only the request's data and geometric proxies. The change applies to
3D refinement from step 4 onward.

Test against exp_011 under the same five proposals per run on both
development cases and seeds 11 and 29. Predict 20 feasible proposals,
at least one lower 3D step-4 compliance, and a normalized mean below
1.438109222182716 by more than 1e-9. Compare step-4 compliance and stress
p95 by seed using the controller's full-precision values. The 2D reference
best is 0.16108351936156276 for both seeds.
