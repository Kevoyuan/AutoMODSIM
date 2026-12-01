# Single-cell exchange favoring loaded bridges

At 75% volume, exp_003's step-4 batch raised compliance from 0.16150134
to 0.17071998 in both 2D seeds and from 0.01602079 to 0.01667461 in
3D seed 11. It lowered compliance from 0.01621123 to 0.01596385 in
3D seed 29. Exp_005's axial face-count penalty left the best aggregate
score unchanged and raised both 2D step-4 results to 0.18145305.
These observations motivate testing a smaller move targeted at a vacancy
with loaded material on both sides. The traces give batch outcomes, so
they cannot identify which individual swaps helped.

Keep exp_003 through step 3. From step 4, limit each proposal to one
successful exchange. Add a bonus to each vacancy's existing rank equal
to 0.65 times the largest, across coordinate axes, of the smaller
normalized incumbent energy on the two opposite faces. Missing or
zero-energy neighbors contribute zero. This favors filling a gap between
loaded cells over extending a feature based on one hot neighbor. Retain
the section-aware removal ranking and connectivity checks.

Predict 20 feasible proposals across the two development cases and seeds
11 and 29 under the same five-proposal limit, and a normalized mean below
1.444872855971495 by more than 1e-9. As a secondary check, predict a worst
step-4 compliance increase below exp_003's 5.71% relative to the preceding
incumbent. Compare best compliance against 0.16150134092585297 for both
2D seeds, 0.0160207941086628 for 3D seed 11, and 0.015963847348486996
for 3D seed 29. This tests the combined ranking and move-size change.
The controller evaluates compliance and applies the existing acceptance rule.
