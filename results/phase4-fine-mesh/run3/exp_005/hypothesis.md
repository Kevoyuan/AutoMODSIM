# Hypothesis

Filling short spanwise gaps in the 3D incumbent at step 3 will improve best compliance for at least one 3D seed and lower normalized mean best compliance below 1.4193887662397036 relative to exp_001. Test both development cases with seeds 11 and 29 under the existing proposal limits. Require a feasible best result in all four runs.

In exp_001, all 20 proposals were feasible at 75% volume. Both 3D runs reached their best at step 0 (0.01597529 and 0.01597479). Their step-3 geometric restarts scored 0.017052 and 0.018027. The within-section swaps in exp_004 brought those step-3 scores to 0.015991 and 0.016001, close to the incumbents, but one 2D swap proposal scored 0.795878. These traces motivate a 3D-only test of directly closing gaps in spanwise load paths while retaining the accepted 2D procedure.

A candidate bridge fills one void cell between opposing occupied spanwise faces. Rank gaps by the lower of the two neighboring strain-energy signals plus a section prior. Fund each bridge at the volume cap by removing a cell with low energy, low geometric priority and few occupied spanwise faces. Check face connectivity after each exchange and protect the bridge and its two ends for the rest of the proposal. Limit the proposal to one exchange per 32 target cells, with at least one attempted when a gap is available. If no exchange succeeds, use the existing geometric restart.

Compare the step-3 proposal with the incoming incumbent and the original step-3 score for each 3D seed. Record whether the bridge exchange ran, proposal feasibility, final per-run best compliance and the normalized mean. The controller measures compliance.
