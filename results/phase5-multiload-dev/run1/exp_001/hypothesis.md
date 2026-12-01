# Connectivity-preserving strain-energy exchanges

Under the existing development proposal limits and seeds 11 and 29, repairing disconnected initial templates and spending subsequent proposals on strain-energy-guided exchanges will produce a feasible result for every case and seed and reduce normalized mean compliance from 1.9131061693634248 by more than 1e-9.

In exp_000, six of 30 proposals were rejected for disconnected solids before FEM. Both 2D seeds were 60% feasible and reached 0.192503 compliance even though other feasible proposals reached as high as 0.439896 at the same volume fraction. In 3D, seed 11 ranged from 0.015950 to 0.037099 at the same fraction. Multi-load seed 11 repeated a 0.017646 compliance result before reaching 0.013890, and the two load compliances varied substantially across proposals. These traces motivate preserving the incumbent's load paths and using the combined cell energy to target changes.

Start with the existing sampled template. If it is invalid, carve a connected layout from the domain while prioritizing the template's occupied cells. Once the controller supplies a feasible incumbent, add a small batch of face-adjacent void cells ranked by neighboring occupied-cell strain energy and face contacts. Reclaim volume from low-energy occupied cells while checking pad retention and face connectivity after each deletion. Neighbor energy is a proxy for where added material may help and is tested by the controller's compliance results.

Compare geometry rejection counts and final per-case, per-seed best compliance against exp_000, then apply the program's existing aggregate acceptance rule. The predicted geometry rejection count is zero on the six development runs. A lower rejection count alone does not establish a compliance improvement.
