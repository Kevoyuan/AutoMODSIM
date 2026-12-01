# Cross-sectional stiffness during the 3D initial carve

Exp_002 evaluated all 20 proposals at the 0.75 volume fraction. Its
3D opening compliances were 0.01723498 and 0.01720183 for seeds 11
and 29, identical to exp_001. The exchanges brought the best values
to 0.01628440 and 0.01608619, still above exp_000's 0.01427946 and
0.01519094. Exp_003 changed the neighborhood energy estimate and
finished at 0.01630298 and 0.01615529. This iteration targets the
starting geometry.

Hypothesis: At fixed volume, ranking 3D carve deletions by their
marginal effect on section stiffness will lower the mean opening
compliance across both seeds. Static geometric ranking cannot tell
when earlier deletions have already thinned a section. For each
spanwise slice, estimate bending compliance from inverse centroidal
second moment weighted by squared distance to the tip, with a small
area regularizer. Add an inverse-area shear term and retain chord/web
priority as a geometric bias. Recompute the affected section after
each connected deletion. A slice that has already lost area or
bending stiffness should become more expensive to thin further.

Using the existing five proposal slots per case and seeds 11 and 29,
predict 20 feasible proposals, mean step-0 3D compliance below
0.017218404, and mean best 3D compliance below 0.016185299.
Compare step-0 and best compliance per seed with exp_002. The 2D
traces serve as controls and should match. Aggregate acceptance
requires normalized mean best compliance below 1.3468198816628988.
The section proxy assumes cantilever bending and shear dominate and
its predictions will be tested by the controller.
