# Account for faces opened by 2D material exchanges

In exp_017, both 2D seeds opened at 0.18008161694042402 and reached
0.15012621553987854 on proposal five. The improvement from proposal
three to four was only 0.00081948884695454. All 20 proposals were
feasible. The current swap score rewards closing faces near loaded
cells and penalizes deleting an energetic cell, but omits faces the
deletion opens on surviving energetic neighbors.

I hypothesize that scoring the net change in exposed faces around
surviving energy-bearing cells will lower mean best 2D compliance.
For a surviving cell with e exposed domain-neighbor faces and d total
domain-neighbor faces, use the exposure cost e(e+1)/(2d) times its
existing normalized energy penalty. The swap score includes the
difference in this cost across both neighborhoods, alongside the
existing deletion penalty and geometric cost. This preserves the
existing marginal reward for an isolated addition and charges for
exposing loaded neighbors during removal. A face opened and another
closed on the same cell cancel in this term.

Compare against exp_017 on both development cases and seeds 11 and 29
with five proposals per run. Predict a two-seed mean best 2D compliance
below 0.15012621553987854, identical opening scores and 3D traces, and
20 feasible proposals. Apply the controller's existing feasibility gate
and require normalized mean best compliance to improve over
1.3117745503988263 by more than 1e-9.
