# Longitudinal overlap of transverse webs in 3D

In accepted exp_017, the 3D opening compliances were approximately
0.0155132 and 0.0155660 for seeds 11 and 29. Both runs reached
0.0143048 on proposal four and 0.01414979399960875 on proposal five.
Each proposal used 75% of the domain. Exp_010 reached the same 3D
proposal scores as its parent exp_009 after widening the swap search,
which motivates changing what the surrogate measures.

I hypothesize that adjacent slices with overlapping transverse webs
transfer shear more effectively. The current slice penalty counts
transverse faces independently, so it assigns the same web cost to
aligned and laterally staggered faces with equal per-slice counts.
For each longitudinal cut and transverse depth level, count fully
occupied 2-by-2 longitudinal–depth blocks at matching lateral
coordinates. Add a penalty proportional to
(available blocks + 0.5) / (occupied blocks + 0.5) - 1, weighted by
the existing transverse shear-flow profile. Use coefficient 0.30
divided by the number of transverse depth interfaces, compared with
0.45 for the existing per-slice web term. Apply this term to both
addition and removal deltas on 3D follow-ups using the controller's
incumbent and energies.

Compare with exp_017 on both development cases and seeds 11 and 29,
with five proposals per run. Predict a two-seed mean best 3D compliance
below 0.01414979399960875, matching 3D openings and 2D traces, and
20 feasible proposals. Use the existing controller gate and require
normalized mean best compliance to improve over 1.3117745503988263
by more than 1e-9.
