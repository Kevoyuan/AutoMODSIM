# Complete parallel edges in the step-2 3D exchange

At the existing development cases, seeds 11 and 29, and proposal limits,
adding adjacent void cells as a pair alongside an energized solid edge will
improve step-2 compliance in at least two of the four 3D traces and lower
the normalized development mean below exp_004's 1.6261159762484219 by more
than 1e-9. Every case and seed must yield a feasible best.

At 75% volume in exp_004, step 2 regressed against step 1 in all four 3D
traces. Cantilever seed 11 rose from 0.01677021 to 0.01744193, and seed 29
rose from 0.01701357 to 0.01740828. The multi-load regressions were smaller
(0.01143580 to 0.01163416 and 0.01168919). The existing edge bonus rewards a
cell for a possible parallel continuation. Testing the whole pair targets
whether completing that continuation makes the exchange more effective.

Within the existing 4% budget, rank adjacent void pairs by the weaker
measured energy of the two incumbent cells on a matching parallel edge,
with the existing geometry prior. Insert both cells before trimming,
and accept the pair only when pad protection, connectivity, volume and
parallel support survive trimming. Recompute candidates after each pair.
Use the existing single-cell rule for any remaining exchange budget.

Compare step-2 compliance, retained best compliance, proposal feasibility,
and normalized mean with exp_004 using the controller. Record the emitted
paired-cell count to check whether the proposal exercised the new rule.
