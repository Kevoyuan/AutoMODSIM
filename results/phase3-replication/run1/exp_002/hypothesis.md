# Hypothesis

Ranking cell removal by its effect on the entire cross-section will improve the
3D starting designs while preserving the feasibility gains of connected erosion.
At the existing five proposals per case and seed, I predict 20 feasible
proposals, first-proposal 3D compliance below 0.020 on both seeds, and a
controller normalized mean best compliance below 1.4088021618580274.

At a volume fraction of 0.75, the previous connected erosion experiment
started at 0.0363216 compliance on both 3D seeds and recovered to 0.0169279
and 0.0170613. The random baseline found 0.0142795 and 0.0151909. In 2D,
connected erosion improved the best results to 0.1524626 and 0.1522749
from 0.1656035 on both seeds. It also avoided the five disconnected proposals
seen in the random baseline. The 3D recovery over the five proposals suggests
that spending fewer evaluations on repairing the first layout could matter.

The proposal minimizes a section proxy combining inverse centroidal bending
inertia weighted by squared distance to the loaded end, inverse area for shear,
and a preference for continuity along the span. It estimates the loaded end
from the axial pad counts and uses the observed second-coordinate load
direction. Recomputing the centroid and inertia after each deletion penalizes
unbalanced thinning and weak sections. Step 2 independently constructs a
layout with higher shear and continuity weights. Other later proposals make
volume-preserving exchanges around the incumbent, combining the section
proxy with measured cell energy and adjacent energy when ranking additions.

Evaluate through the controller on both development cases and seeds 11 and 29.
Record first-proposal compliance, feasibility at each step, the best compliance
for each case and seed, and the normalized mean. Each prediction fails if its
threshold is missed. Controller retention still depends on feasible results
for all case-seed pairs and a normalized improvement greater than 1e-9.
