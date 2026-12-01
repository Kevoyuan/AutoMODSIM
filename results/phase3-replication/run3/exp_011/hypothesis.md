# Measure shared faces in the 3D shear proxy

The accepted exp_010 lowered step-0 3D compliance from 0.01806277 and
0.01808786 in exp_004 to 0.01555413 and 0.01569573 for seeds 11 and 29.
Its best values reached 0.01464230 and 0.01455674. All 20 proposals
were feasible. Exp_005 penalized loss of spanwise overlap and raised
both opening compliances above 0.0209.

Exp_010 estimates the ligament at each interface between bending rows
using the smaller row's cell count. If the rows have material at
different width positions, that estimate overstates the area available
to transfer shear. Use the actual number of shared faces and compute
the marginal flexibility separately for each proposed cell deletion.
This favors retaining an aligned ligament where the first moment
predicts high shear flow. Keep the existing flexibility weights and
the 0.5-face floor so this comparison isolates the ligament estimate.

With the same five proposal slots per case and seeds 11 and 29,
predict 20 feasible proposals, mean step-0 3D compliance below
0.01562493, and normalized mean best compliance below 1.277442093034937
(the exp_010 score less the required improvement). Compare the opening
and best compliance per 3D seed and use the unchanged 2D traces as
controls. A better opening mean with no aggregate improvement would
support the initialization prediction alone.
