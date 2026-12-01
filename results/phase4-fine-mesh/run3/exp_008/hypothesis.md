# Hypothesis

At step 4, moving material outward within individual cross-sections of the 3D incumbent will reduce compliance below the incoming incumbent for at least one of seeds 11 and 29. Test both development cases and both seeds under the existing proposal limits. Require a feasible best result in all four runs and an improvement greater than 1e-9 from exp_005's normalized mean best compliance of 1.4140063266001999.

In exp_005, all 20 proposals were feasible at 75% volume. The 3D step-3 gap fills achieved best compliances of 0.01584799 and 0.01585604 for seeds 11 and 29. The step-4 energy exchanges raised compliance to 0.01944635 and 0.02050741. Exp_007's axial-contact rule reproduced both incumbent compliance values at step 4. Earlier within-section continuity swaps in exp_004 also failed to improve either 3D incumbent. These results motivate testing centroidal bending inertia as the criterion for redistributing material within a slice.

Rank volume-neutral swaps within each spanwise slice by their predicted reduction in reciprocal centroidal inertia, weighted by squared distance to the tip and discounted by the donor's strain-energy signal. Compute the centroid shift for each pair and recompute slice properties after each successful swap. Require two retained face contacts for each addition, preserve pads and face connectivity, and attempt at most one swap per 75 incumbent cells with a minimum cap of one. If no pair qualifies, return the incumbent.

Use the reported exchange count to identify whether step 4 changed the mask. Compare step-4 compliance with the incoming incumbent and the corresponding exp_005 proposal, then compare per-run best compliance and the normalized mean. The controller measures compliance.
