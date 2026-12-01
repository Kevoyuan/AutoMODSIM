# Connectivity-preserving carving and energy-guided exchanges

The random baseline lost five of 20 proposals to disconnected solids, including two in each 2D run. At the same 0.75 volume fraction, feasible 2D proposals ranged from 0.192503 to 0.439896 in compliance, and feasible 3D proposals ranged from 0.015950 to 0.037099. These spreads motivate changing where material is placed as well as preventing lost proposals.

Carve low-priority material from the pad-containing component while checking face connectivity after each deletion. The initial ranking retains material farther from the bending neutral axis, emphasizes the mounting end, and favors a central web in 3D or a diagonal link in 2D. Once the controller supplies positive incumbent cell energies, exchange a small fraction of low-ranked occupied cells for adjacent vacant cells ranked by neighboring energy and beam geometry. Neighboring energy is a heuristic for placing new material.

Under the same proposal limits on both development cases and seeds 11 and 29, predict zero disconnected proposals, a feasible best result in all four runs, and a normalized mean score below 1.6142991568812968 by more than 1e-9. Compare per-run best compliance against 0.1925030242 for both 2D seeds and 0.0159502681 and 0.0172401581 for 3D seeds 11 and 29, respectively. Leave compliance evaluation to the controller.
