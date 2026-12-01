# Hypothesis

Jointly ranking addition and removal pairs in the final 3D proposal will
beat exp_007's step-4 compliance on at least one seed and lower the
normalized mean best compliance by more than 1e-9 from 1.3106747437779689.
I predict all 20 proposals will remain feasible under the existing five
proposals per case and seed.

At 75% volume in exp_007, the two contact-preserving swaps reduced 3D
compliance from 0.014279458 to 0.014161324 on seed 11 and from 0.014281748
to 0.014241248 on seed 29. The accepted algorithm first ranks additions
by contact energy, then takes the lowest-energy feasible donor. A donor
with low measured energy can still sit between two energetic occupied
faces. Removing it may weaken a local load path while leaving the body
face-connected.

Keep the two-swap limit and the existing sum of the two strongest contact
energies as the addition benefit. Score each feasible pair by this benefit
minus the donor's energy and the sum of the weaker face energy along each
occupied opposing pair through the donor. Recompute the rankings after
each swap, protect retained addition contacts, and check face connectivity
before committing. The opposing-face term is a geometric proxy for load
path continuity whose effect on compliance the controller will test.

Compare step-4 compliance against exp_007 at full precision on both 3D
seeds. Use both 2D traces and 3D steps 0–3 as controls. Record feasibility,
occupied fraction, and final normalized mean under the existing controller
retention rule.
