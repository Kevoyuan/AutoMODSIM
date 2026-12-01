# Preserve spanwise face area in final 3D refinement

In accepted exp_009, the 3D seed 11 final batch increased compliance
from 0.01602079 to 0.01667461 and stress p95 from 4.45 to 4.55 MPa at
75% volume. The same stage improved seed 29 from 0.01621123 to
0.01596385 even as stress p95 rose from 4.43 to 4.50 MPa. In 2D the
accepted paired exchange improved both final proposals from 0.16150134
to 0.16108352. These whole-proposal measurements motivate testing a
smaller, coordinated 3D move with an explicit load-transfer proxy.

For the final 3D proposal, rank connected two-exchange sequences using
incumbent cell energy, geometric priority, section bending cost, and
the net change in a shear flexibility proxy. The proxy sums the
reciprocal occupied axial face count over cuts within the current
occupied span. Weight each exchange's change by 0.35 after scaling by
the mean current cut cost. Each cut gives equal area to every axial
face. Account for faces shared by the added and removed cells by
scoring removal after addition. Search up to eight first exchanges
with distinct addition sites and recompute geometry for the second
exchange. Keep steps 0–3 and the 2D path as in exp_009.

With five proposals per run on both cases and seeds 11 and 29,
predict 20 feasible proposals, a final 3D seed 11 compliance below
0.0160207941086628, and a normalized mean below 1.4429449195542379
by more than 1e-9. Compare the seed 29 run best against
0.015963847348486996 to quantify any loss from replacing its final
batch. The controller measures compliance and applies the existing
acceptance rule.
