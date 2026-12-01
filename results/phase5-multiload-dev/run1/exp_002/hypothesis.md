# Small paired exchanges for late refinement

Replacing the fourth, largest exchange in each batch-size cycle with a small
sequence of connected one-cell swaps will improve the step-4 proposal's
compliance in at least four of the six development runs and reduce normalized
mean best compliance below 1.7449405784940488 by more than 1e-9, with a feasible
result for every case and seed.

All 30 exp_001 proposals were feasible at 75% volume. The step-4 exchange
worsened compliance relative to the incumbent in five runs. For example,
cantilever_2d seed 29 rose from 0.152673 to 0.160608, and cantilever_3d seed 11
rose from 0.015928 to 0.017065. Multi-load seed 29 improved from 0.014347 to
0.014308, so smaller swaps could sacrifice progress on that run. The traces
motivate testing whether the final batch changes too many cells at once.

Keep initialization and the first three exchanges from exp_001. At step 4,
use up to 1.25% of target volume, rounded to the nearest cell with a minimum
of one, for sequential additions paired with connected trimming. Recompute
face contacts and neighboring occupied-cell energy after each swap. Protect
the pads and all additions within the proposal, and exclude removed cells
from re-addition. New cells have no measured energy, so exclude them from
the neighbor-energy average until the controller supplies a new evaluation.

Compare step-4 compliance and final best compliance with exp_001 on all
development cases and seeds 11 and 29 under the same five-proposal limit.
Apply the program's aggregate acceptance rule and record geometry rejection
counts. Proposal rankings are geometric and energy-based proxies. The
controller will test their effect on compliance.
