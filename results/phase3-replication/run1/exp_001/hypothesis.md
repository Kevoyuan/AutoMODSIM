# Hypothesis

Connected erosion ranked by a cantilever bending proxy, followed by small
energy-guided exchanges around the best evaluated mask, will yield feasible
proposals at all five steps on both development cases and seeds 11 and 29.
With the same proposal limits, it will reduce the controller's normalized
mean best compliance below 1.4088021618580274.

The random baseline lost five of 20 proposals to disconnected solids, with
two losses on each 2D seed and one on 3D seed 29. At the same 0.75 volume
fraction, feasible 2D proposals ranged from 0.1656035 to 0.3044399 in
compliance. Feasible 3D proposals ranged from 0.0142795 to 0.0254832.
The recorded reactions point along the second coordinate, so the initial
ranking favors material farther from the neutral axis for bending in that
direction, especially toward the root. A shear floor and a preference for
removing exposed cells temper that ranking. After an evaluation, measured
cell energy protects highly loaded material, and nearby energy ranks candidate
additions. Each removal is checked for face connectivity.

Compare per-proposal feasibility and each case/seed's best compliance through
the controller. The baseline best values for seeds 11 and 29 respectively
were 0.1656035 and 0.1656035 in 2D, and 0.0142795 and 0.0151909 in 3D.
The all-proposal feasibility prediction fails if any proposal is rejected.
The improvement prediction fails if the normalized mean drops by at most
1e-9 or any case/seed has no feasible result.
