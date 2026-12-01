# Account for coupled bending in the 3D initial carve

Exp_011 used all 20 proposal slots feasibly. Its 3D openings were
0.0159102 and 0.0158341 for seeds 11 and 29. Later exchanges brought
those scores down to 0.01461961 in slot 3 and 0.01438712 in slot 4,
respectively. Exp_012 kept the openings and changed how exchanges were
ranked, raising mean best 3D compliance to 0.01535579. Exp_013 reduced
late exchange sizes and raised seed 29's best to 0.01444045. These
results motivate testing a change to the opening geometry while retaining
the accepted exchange heuristic.

The accepted carve estimates bending stiffness from a section's height
distribution. When material is distributed diagonally across the width,
the product of inertia couples vertical and lateral bending. For the
same height moment, that coupling increases flexibility under a vertical
bending moment with free lateral curvature. Use the effective stiffness
obtained by subtracting the squared product of inertia divided by the
width moment. Retain the existing height regularizer and apply the same
per-cell regularizer to the width moment. Recompute the centered moments
for each candidate deletion using the centroid shift. Keep the existing
shear term, exchange algorithm, and 2D path.

With five proposal slots per case and seeds 11 and 29, predict 20 feasible
proposals, mean opening 3D compliance below 0.01587214, and mean best 3D
compliance below 0.014503365, using the rounded exp_011 means. Compare
opening and best compliance for each seed and use the 2D traces as
controls. An opening gain alone supports the carve prediction only.
The controller's acceptance criterion remains a normalized mean
improvement greater than 1e-9 from 1.2732352966581244.
