# Rank exchanges by net section stiffness

The accepted exp_003 achieved 20 feasible proposals and a normalized mean
of 1.444872855971495. Its step-4 proposal increased compliance from
0.1615013 to 0.1707200 in both 2D runs and from 0.0160208 to 0.0166746
in 3D seed 11. The same step improved 3D seed 29 from 0.0162112 to
0.0159638. These results motivate changing the choice of exchange pairs
while retaining the batch sizes.

I hypothesize that joint ranking from step 2 will improve the normalized
mean by accounting for the stiffness gained at the addition site as well
as the stiffness lost at the removal site. At each exchange, shortlist
eight incumbent-boundary vacancies by the existing energy and geometry
rank plus their marginal bending benefit. Try pairs in order of combined
energy and geometry score plus the normalized net change in squared
cantilever moment divided by section inertia. Compute the removal change
after the tentative addition so same-section pairs use the correct net
change. Commit the highest-ranked connected pair and update section
moments before ranking again. Preserve the initial carve and first
refinement.

With five proposals per run on both development cases and seeds 11 and
29, predict 20 feasible proposals and a normalized mean below
1.444872855971495 by more than 1e-9. As a secondary check, predict the
worst 2D step-4 increase relative to the preceding incumbent will be
below exp_003's roughly 5.7%. Report best compliance for each run against
0.16150134092585297 for both 2D seeds, 0.0160207941086628 for 3D seed 11,
and 0.015963847348486996 for 3D seed 29. The controller measures compliance
and applies the existing acceptance rule.
