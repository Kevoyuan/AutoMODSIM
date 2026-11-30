# Connectivity-preserving trimming and energy-guided exchanges

The random baseline lost five of 20 proposals to disconnected solids, including two of five on each 2D seed. The feasible proposals already occupied 75% of the domain. At that same volume, observed compliance ranged from 0.16560 to 0.30444 in 2D and from 0.01428 to 0.02548 in 3D, so material placement matters within the existing cap.

Start with the pad-containing domain component and trim it one cell at a time, checking face connectivity after each deletion. The removal ranking favors retaining outer bending fibers and a central shear path. Its bending direction follows the second coordinate, consistent with the direction of the recorded reactions in both development cases. Once an incumbent is available, exchange low-priority occupied cells for adjacent void cells. Use incumbent cell energies and face-neighbor averages to rank these moves, with the geometric ranking as a prior. The neighbor average is a proxy for where added material might help.

Under the same proposal limits on both development cases and seeds 11 and 29, predict zero disconnected proposals, a feasible result in all four case/seed pairs, and a normalized mean best compliance more than 1e-9 below the baseline of 1.4088021628580274. The controller's connectivity labels and best-compliance scores test these predictions.
