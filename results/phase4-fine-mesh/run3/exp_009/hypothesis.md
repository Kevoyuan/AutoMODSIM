# Hypothesis

A single volume-neutral swap ranked by the bending inertia and area of shared axial faces will improve step-4 compliance over the incoming incumbent for at least one 3D development seed. Under the existing proposal limits, require a feasible best result for both cantilevers and seeds 11 and 29, and a normalized mean best compliance below 1.4140063256001999.

In exp_005, all 20 proposals were feasible at 75% volume. Step-3 axial gap fills reduced 3D compliance from 0.01597529 and 0.01597479 to 0.01584799 and 0.01585604 for seeds 11 and 29. The step-4 energy exchanges scored 0.01944635 and 0.02050741. In exp_008, swaps ranked by within-slice inertia scored 0.0159668 and 0.0159755 at step 4, both above their incoming incumbents. A slice can have high inertia while sharing relatively few outer faces with its neighbors. The proposed ranking tests whether preserving that overlap improves load transfer.

For the 3D step-4 proposal, score each candidate swap using the change in reciprocal centroidal inertia and reciprocal area of the occupied face overlaps at affected spanwise interfaces. Weight the bending term by squared distance to the tip and discount predicted gains by the donor's strain-energy signal. Consider donors within one slice of the addition. Apply the highest-ranked positive-gain swap that preserves connectivity, or return the incumbent if none qualifies. The method parameter records whether the mask changed.

Compare step-4 compliance with the incoming incumbent for each 3D seed, and compare feasibility, per-run best compliance and normalized mean with exp_005 using the existing controller.
