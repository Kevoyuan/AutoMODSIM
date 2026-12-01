# Hypothesis

At step 4, adding a two-face transverse shortcut between loaded branches of
the 3D incumbent will lower compliance below the incoming incumbent for at
least one of seeds 11 and 29. Run both development cantilevers and both seeds
under the existing proposal limits. Require a feasible best result in all four
runs and normalized mean best compliance below 1.4140063256001999.

In exp_005, all 20 proposals were feasible at 75% volume. The step-3 axial gap
fills improved 3D compliance from 0.01597529 and 0.01597479 to 0.01584799 and
0.01585604. At the same volume, the broad step-4 exchanges scored 0.01944635 and
0.02050741. The step-4 axial-contact and shared-face stiffness trials in exp_007
and exp_009 reproduced the incoming compliance for both seeds. The within-slice
inertia trial in exp_008 made both worse, at 0.01596678 and 0.01597546.

The new step-4 proposal tests whether shortening a transverse detour between
two loaded branches improves load transfer. It adds a cell that joins two
same-slice neighbors whose shortest face-connected path in the incumbent
exceeds four edges. It ranks candidates by the lower of the two normalized
energy signals and, at the volume cap, funds one addition from a low-energy
donor with a penalty for breaking axial contacts. Each accepted exchange keeps
both endpoints, all pads, and one connected component. If no exchange qualifies,
the proposal returns the incumbent. The step-4 method and compliance will show
whether the shortcut was exercised and whether the predicted improvement occurred.
