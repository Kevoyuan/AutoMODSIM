# Use coupled bending stresses in the 3D shear proxy

Exp_014 evaluated all 20 proposals at 75% volume. Compared with exp_011, its
coupled bending carve improved both 3D openings to 0.015740492 and 0.015691003
for seeds 11 and 29. Seed 11 reached 0.014337863 in slot 4. Seed 29 regressed
from 0.014708594 in slot 2 to 0.014797565 in slot 3 and finished at 0.014624609,
above its exp_011 best of 0.014387117.

The carve now uses the same lateral curvature correction as the bending
tensor when estimating shear flow. For each candidate deletion, it integrates
the centered linear stress profile across the bending rows, including the
width coordinate of the cells in each row. It divides the cumulative row
moment by the effective shear-proxy inertia and weights the squared flow by
the inverse shared-face count. For zero product of inertia the formula
reduces to the prior shear estimate. Keep the existing energy exchanges and
use the 2D traces as controls.

With five proposal slots per case and seeds 11 and 29, predict 20 feasible
proposals and mean best 3D compliance below the exp_014 mean of 0.014481236
(rounded). Compare the opening and best compliance for each seed. The
opening comparison tests the direct effect of the carve, and the best
compliance measures the result after the energy exchanges. The controller's
normalized mean improvement threshold remains greater than 1e-9 from
1.2722671352318762.
