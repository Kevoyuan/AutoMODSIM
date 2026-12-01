# Reinforce energized edges in the second 3D exchange

At the existing development proposal limits and seeds 11 and 29, a 4% exchange at step 2 that favors widening energized solid edges will improve the normalized development mean by more than 1e-9 from exp_002's 1.6265706289596664. Every case and seed must yield a feasible best, and at least one of the four 3D traces should improve both its step-2 compliance and its retained best.

At 75% volume, exp_002's step-2 proposal regressed in three of four 3D traces relative to step 1. Multi-load seed 11 rose from 0.011436 to 0.012211 and cantilever seed 11 rose from 0.016770 to 0.016980. The smaller, bridge-weighted step 4 improved all four incumbents. Exp_003's final-step donor and receiver pairing reproduced the exp_002 compliance traces. This trial targets the earlier exchange, where the 8% batch ranks additions by the hottest single neighbor.

For each frontier cell, combine its hottest surviving incumbent face neighbor with the strongest adjacent incumbent edge that the cell could widen. A qualifying edge has a parallel in-domain face edge starting at the candidate. Its contribution is the weaker measured energy of its two endpoints. Recompute support after each deletion, preserve pad and connectivity checks, and halve the step-2 exchange size. This tests the ranking and batch size together and retains the final bridge-weighted rule.

Compare step-2 compliance, retained best compliance, proposal feasibility, and normalized mean with exp_002 through the controller. Edge energy is a proxy for where extra width may help. The controller measures the compliance effect.
