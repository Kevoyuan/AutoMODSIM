# Joint donor and receiver selection for final 3D refinement

At the existing development proposal limits and seeds 11 and 29, scoring
each final 3D addition together with its removal will reduce the normalized
development mean below exp_002's 1.6265706289596664 by more than 1e-9,
with a feasible best for every case and seed. At least one of the four 3D
case/seed pairs should improve its retained best compliance.

In exp_001 all four final 3D proposals regressed. The smaller bridge-weighted
exchanges in exp_002 improved all four, but by different amounts. At 75%
volume, the final cantilever_3d proposal reduced compliance from 0.016771 to
0.015925 for seed 11, and from 0.016116 to 0.016027 for seed 29. For
multi_load_dev seed 11, both loads improved, from 0.009515 to 0.009265 and
from 0.013227 to 0.012981. These results motivate keeping the 2.5% exchange
budget while testing how the algorithm chooses the removed material.

For each frontier cell, test up to eight donors ranked by their incumbent
energy plus a penalty for bordering energized material, with the existing
geometry prior. Recompute the receiver's bridge score after excluding the
donor and rank connected, pad-preserving pairs by the receiver score minus
the donor cost. Refresh costs and supports after each accepted pair. If no
pair is found, the refinement keeps its current mask.

Use the controller to compare feasibility, final-proposal compliance by
load, and retained best compliance with exp_002. The energy-based pair
score is a heuristic. The measured compliance determines the outcome.
