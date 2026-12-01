# Repair sampled layouts and reinforce loaded seams

Exp_000 lost five of 20 proposals to disconnected solids. Its feasible 2D
seed-11 proposals ranged from 0.192503 to 0.439896 at the same 0.75 volume
fraction. Exp_001 reached 20 feasible proposals, and its 3D seed-29 compliance
fell from 0.030323 on the first proposal to 0.016392 on the fifth. Even with
that improvement, its normalized mean was 1.690389. Exp_002 also reached
20 feasible proposals, with a higher normalized mean of 2.367319 and several
repeated compliance values within individual runs.

The hypothesis is that repairing sampled layouts preserves useful geometric
diversity, and that adding a contiguous patch along a seam with high-energy
solid neighbors can improve an incumbent within one proposal. Keep the
sampled layout unchanged when it already fills the budget and is feasible.
Otherwise retain the main pad-bearing component, reconnect missing pads and
prefer the original sampled cells during refill. Use the fourth proposal for
the patch exchange when usable incumbent energies are available. Pay for the
patch by removing low-energy boundary cells while checking face connectivity
after each removal. Neighbor energy ranks void candidates heuristically.

With the same five proposals per case and seeds 11 and 29, predict 20 feasible
proposals and a controller-normalized mean below 1.6142991568812968 by more
than 1e-9. Also predict that at least one patch proposal lowers compliance
relative to the best feasible proposal from the first three steps of its run.
Check the returned method to distinguish an actual exchange from a seed
proposal. Report each run's best compliance alongside the aggregate result.
