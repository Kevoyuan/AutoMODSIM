# Protect reinforcement attachments during 3D exchanges

At 75% volume, exp_004 evaluated all 20 proposals. Its 3D best compliances
were 0.01602104 and 0.01600127. Seed 29 regressed from 0.01708288 at step 1
to 0.01714083 at step 2. Exp_006 changed which cells were added and reached
0.01623167 and 0.01601007. Both experiments ranked removals by individual
cell energy and geometric priority.

In 3D, give each addition's highest-energy occupied face neighbor last
priority for removal. Rank other removal candidates using the original
score plus half the mean normalized energy of their occupied face
neighbors in the incumbent. A connected deletion can still thin the
material around a stressed region. The neighborhood term should shift
deletions toward consistently low-energy regions, while the attachment
priority should help additions retain the contact that motivated them.
The original connectivity check still applies to every deletion.

With the same five proposals per case and seeds 11 and 29, predict 20
feasible proposals, a mean best 3D compliance below 0.016011152785, and a
normalized mean best compliance below 1.3392010094394216. Compare best
compliance and improving exchange counts per seed with exp_004. Expect
the opening 3D proposals and the full 2D traces to match exp_004.
The controller will test these predictions.
