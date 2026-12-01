# Hypothesis

A fixed-volume exchange that joins staggered axial paths in the 3D step-4 proposal will improve final best compliance for at least one of seeds 11 and 29. Across both development cases and both seeds, require a feasible best result in all four runs and a normalized mean best compliance below 1.4140063256001999 under the original per-case proposal limits.

In exp_005, all 20 proposals were feasible at 75% volume. The 3D step-3 single-cell axial bridges improved the incoming incumbents from 0.01597529 and 0.01597479 to 0.01584799 and 0.01585604. At the same volume, the step-4 energy exchanges then scored 0.01944635 and 0.02050741. Earlier within-section swaps in exp_004 also failed to improve either 3D incumbent. The new proposal tests whether explicitly joining offset axial paths can extend the gains from straight gap fills.

Each bridge fills two face-adjacent voids in the same spanwise slice. One touches incumbent material in the preceding slice and the other touches incumbent material in the following slice. Rank pairs by the weaker endpoint's strain-energy signal plus the mean geometric prior scaled by 0.25. Fund each pair with low-priority removals checked for face connectivity. Commit a pair only when both additions fit the volume cap, and protect the bridge and its endpoints during subsequent exchanges. Cap additions at two cells or one cell per 32 target cells, whichever is larger. If no pair succeeds, use the existing step-4 exchange.

Compare step-4 compliance with the incoming incumbent and the corresponding exp_005 step-4 result. Record the proposal method so the controller can distinguish a bridge test from a fallback. Report proposal feasibility and final best compliance for each run using the existing controller.
