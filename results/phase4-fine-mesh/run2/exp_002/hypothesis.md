# Allocate volume by marginal section compliance

At 75% volume, exp_000 lost five proposals to disconnected solids. Its
feasible seed-11 proposals ranged from 0.192503 to 0.439896 in 2D and
from 0.015950 to 0.037099 in 3D. Exp_001 made all 20 proposals feasible,
but its 2D seed-11 compliance improved from 0.313833 to 0.201729 over five
proposals and still missed the accepted 0.192503. This motivates improving
the initial volume allocation as well as refining the incumbent.

Rank removals by their marginal increase in a cantilever section cost,
using squared bending moment divided by the occupied section's centroidal
second moment and a shear term inversely proportional to occupied area.
Recompute the cost after each removal and penalize severing longitudinal
cell adjacencies. Preserve connectivity and all pads throughout pruning.
For feedback proposals, regrow a one-cell band around the best mask and
reprune, using measured cell energy to discourage removal of loaded
incumbent material. This tests whether allocating material according to
the current section stiffness improves on fixed flange and web priorities.

With the same five proposals per case and seed (11 and 29), predict 20
feasible proposals, a 2D best below 0.1925030241771265 for at least one
seed, and a controller-normalized mean below 1.6142991568812968 by more
than 1e-9. Compare the 3D bests against 0.01595026809492648 and
0.01724015812871304 for seeds 11 and 29 respectively to quantify any
tradeoff.
