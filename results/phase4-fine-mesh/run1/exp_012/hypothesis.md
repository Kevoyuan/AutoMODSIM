# Account for bending transfer across 3D axial cuts

At 75% volume, exp_011's shear-weighted overlap ranking lowered final 3D
compliance from 0.01590796 to 0.01585562 for seed 11 relative to exp_010.
Seed 29 again reached 0.01590796, and both 2D seeds reached 0.16108352.
The seed-11 improvement coincided with a rise in stress p95 from 4.455 to
4.470 MPa. These are whole-proposal measurements.

I hypothesize that including axial face leverage in the final 3D exchange
ranking will improve compliance. Neighboring sections can each have high
section inertia while sharing few axial faces far from the overlap centroid.
Penalizing this geometry should favor restoring flange continuity where the
bending moment is high, while the shear term continues to reward web overlap.

From step 4 in 3D, add a cut bending proxy equal to squared cantilever
moment divided by the centroidal second moment of the occupied axial
faces. Include each face's own second moment and use half a face's own
second moment as a finite denominator for an empty cut. Normalize the
change by the mean cut bending cost of the current search layout and
weight it by 0.175 in the exchange score, alongside the 0.35 shear
term. Score removals after tentative additions so exchanges sharing a
cut use the net change. The earlier steps and 2D search use the accepted
algorithm.

Under the same five proposals per run on both cases and seeds 11 and 29,
predict a feasible best in all four runs, at least one 3D step-4 compliance
below its exp_011 counterpart, and a normalized mean improvement greater
than 1e-9 from 1.438109222182716. Compare the step-4 compliance and stress
p95 by seed. The controller measures these outcomes.
