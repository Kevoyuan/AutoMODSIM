# Hypothesis

A single energy-weighted bypass at 3D step 3 will improve step-3
compliance on both development seeds relative to exp_007 and lower
normalized mean best compliance by more than 1e-9 from 1.3106747437779689.
I predict all 20 proposals will remain feasible.

In exp_007, the 3D step-3 batch increased compliance on seed 11 from
0.014279458 to 0.014547099 and reduced it on seed 29 from 0.014534418 to
0.014281748. Both proposals used 75% volume. The smaller, contact-preserving
step-4 exchanges then reached 0.014161324 and 0.014241248. Exp_010's
alternative donor ranking at step 4 improved seed 29 but lost more on
seed 11, increasing the normalized mean to 1.3115776119914098.

For each frontier vacancy at step 3, consider each pair of opposing occupied
faces. Adding the vacancy creates a two-edge path between them. Rank
vacancies by the sum of the weaker endpoint energy for each pair times
the fraction of its current shortest occupied path saved. Break ties by
contact energy. This favors a connection between two energetic regions
that currently communicate through a detour. Protect all attachment
contacts while selecting a low-energy donor and verify face connectivity.

Compare step-3 compliance at matched occupied fraction and final best
compliance on both seeds under the existing five-proposal budget. The 2D
traces and 3D steps 0–2 are controls. Step 4 uses the existing algorithm and
can receive a different incumbent. Apply the controller's retention rule.
