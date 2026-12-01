# Rank 3D incumbent exchanges by marginal shear flexibility

At 75% volume, exp_011 evaluated all 20 proposals. Compared with exp_010,
its mean opening 3D compliance rose from 0.01562493 to 0.01587214,
while its best 3D compliance improved for both seeds. Seed 11 reached
0.01461961 in slot 3, then regressed to 0.0146661 in slot 4. Seed 29
reached 0.01438712 in slot 4. Exp_008's section-area preservation helped
seed 29 relative to its parent, exp_004, but hurt seed 11. Section area alone
does not identify the faces carrying shear within the section.

A frontier cell can reinforce a high-energy neighbor while leaving the
shear ligament unchanged. Rank 3D additions and deletions using both the
incumbent energy heuristic and the marginal shared-face shear flexibility
of the affected slice. Recompute the geometry term after each accepted
edit so a batch accounts for its earlier changes. Use the carve's shear
weight and cap the exchange contribution at 0.75 in normalized ranking
units. Preserve the opening carve and use the 2D runs as controls.

With the same five slots per case and seeds 11 and 29, predict 20 feasible
proposals and mean best 3D compliance below 0.014503365, the exp_011 mean
rounded to nine decimals. The controller's acceptance criterion remains a
normalized mean improvement greater than 1e-9 from 1.2732352966581244.
Compare each 3D seed's best and its slot 1–4 compliance relative to the
incumbent entering that slot to see whether the exchange ranking improves
the search across both seeds.
