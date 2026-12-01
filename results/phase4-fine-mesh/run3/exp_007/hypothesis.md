# Hypothesis

A small, volume-neutral increase in solid axial face contacts at step 4 will improve final best compliance for at least one 3D seed relative to exp_005. Under the existing controller limits, require a feasible result for both development cantilevers and seeds 11 and 29, and a normalized mean best compliance below 1.4140063256001999.

In exp_005, all 20 proposals were feasible at 75% volume. Step-3 axial gap fills reduced 3D compliance from 0.01597529 to 0.01584799 for seed 11 and from 0.01597479 to 0.01585604 for seed 29. The broader step-4 exchanges scored 0.01944635 and 0.02050741. The staggered-bridge experiment exp_006 produced identical recorded step-4 compliance for both seeds and left the per-run best scores unchanged. These observations motivate testing single-cell axial extensions that can use transverse support and trade away fewer axial contacts than they create.

At step 4 in 3D, rank additions first by axial contacts and then by mean axial-neighbor energy signal plus a geometric prior. A one-contact addition also needs a transverse solid neighbor. Fund each addition by removing a lower-priority cell with fewer axial contacts than the addition creates. Protect pads and the added contacts, and check face connectivity after each swap. Cap the exchange count at one per 96 incumbent cells, with a minimum cap of one. Return the incumbent if no swap succeeds.

Compare the new step-4 proposal with its incoming incumbent and each exp_005 step-4 proposal. Use the reported method and exchange count to identify runs that actually changed the mask. Report proposal feasibility, final per-run best compliance and the normalized mean using the original controller.
