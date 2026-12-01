# Reinforce gaps with opposing loaded faces

At 75% volume, exp_000 lost five of 20 proposals to disconnected solids.
Its fourth proposal (step 3) failed to improve the incumbent in all four
development runs. Its best designs occurred at steps 0, 1, 2 and 4 across
those runs. Exp_001 produced 20 feasible designs and improved 3D seed 29
from 0.030323 to 0.016392, but its normalized mean rose to 1.690389.
Exp_002 reached 2.367319 despite full feasibility. Exp_003 made zero FEM
calls because proposal construction raised a TypeError when coercing sample
parameters to a dictionary. It provides no compliance evidence.

Retain feasible random layouts on the original sampling steps. Repair invalid
samples by pruning the pad-bearing domain component, prioritizing removal
outside the sample and preserving face connectivity after each deletion. On
step 3, use the incumbent's strain energy to rank voids that touch solid on
opposing faces. The geometric mean of the opposing cells' energies favors
gaps with substantial energy on both sides. Test filling up to 6% of the
target volume with these cells, protecting their supporting faces and paying
for additions by removing low-energy boundary material at the same volume.
Use the sampled proposal when a budget-feasible exchange is unavailable.
The opposing-face score is a geometric heuristic for load transfer.

With five proposals per case and seeds 11 and 29, predict 20 feasible
proposals and a normalized mean below exp_000's 1.6142991568812968 by more
than 1e-9. Predict at least one proposal marked `opposing_face_exchange`
improves on the best feasible compliance from steps 0 through 2 of its run.
If no exchange runs, the mechanism prediction fails. Compare final case bests
with 0.192503024 for both 2D seeds and 0.015950268 and 0.017240158 for 3D
seeds 11 and 29 respectively.
