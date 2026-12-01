# Compact voids in the 3D initial carve

At 75% volume, exp_004 evaluated all 20 proposals. Its 3D opening
compliances were 0.01806277 and 0.01808786 for seeds 11 and 29.
The exchanges improved these to 0.01602104 and 0.01600127. Three
subsequent exchange revisions, exp_006 through exp_008, kept those
opening values and had worse aggregate scores. Exp_005 penalized
loss of shared area between spanwise sections and increased both
opening compliances to 0.02095344 and 0.02124639.

The section stiffness proxy ignores the arrangement of cells that
share the same bending height. Test whether a modest perimeter term
helps it form coherent voids and preserve more continuous solid
regions inside and across sections. Add 0.08 times the marginal change
in the number of solid–void faces inside the design domain to the
existing deletion cost. Each occupied face neighbor contributes +1
and each designable void face neighbor contributes −1. The count is
recomputed against the current solid before each deletion. The term
favors extending existing voids and may concentrate cuts enough to
hurt stiffness, which the opening compliance comparison will detect.

Using the existing five proposal slots per case and seeds 11 and 29,
predict 20 feasible proposals, mean step-0 3D compliance below
0.01807531934, and mean best 3D compliance below 0.016011152785.
Compare both metrics per seed with exp_004. The 2D traces are controls
and should match exp_004. Apply the controller's aggregate acceptance
rule against the exp_004 normalized score of 1.3392010104394216.
