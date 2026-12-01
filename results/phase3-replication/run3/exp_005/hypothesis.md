# Preserve load-transfer area between adjacent 3D sections

Exp_004 was feasible on all 20 proposals. At the same 0.75 volume fraction,
its 3D opening compliances were 0.01806277 and 0.01808786 for seeds 11 and 29,
versus 0.01723498 and 0.01720183 in exp_002. Exp_004 recovered through
incumbent exchanges and reached best values of 0.01602104 and 0.01600127.
The opening regression suggests testing whether the carve's slice-wise
stiffness proxy misses how well adjacent sections transfer load.

The revised 3D carve includes the marginal increase in regularized
inverse shared face area across each neighboring spanwise interface.
A deletion that breaks a longitudinal face contact costs more when few
contacts remain. Recompute the affected slice and both neighboring slices
after each connected deletion. This should preserve more continuous
load paths for the same material budget. The 2D traces serve as controls.

With the same five proposals per case and seeds 11 and 29, predict 20 feasible
proposals, mean 3D opening compliance below 0.01807531934, and mean 3D best
compliance below 0.01601115279. Compare opening and best compliance per seed
against exp_004. Aggregate acceptance requires normalized mean best
compliance below 1.3392010094394216.
