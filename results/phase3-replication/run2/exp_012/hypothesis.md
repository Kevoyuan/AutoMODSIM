# Rank late 3D exchanges by axial overlap stiffness

At 75% volume in accepted exp_010, the step-4 mirrored exchange moved
3D compliance from 0.01411319 to 0.01410677 N·mm for seed 11 and to
0.01412268 N·mm for seed 29. Both final proposals had a 95th-percentile
stress of about 4.38 MPa versus 4.42 MPa at step 3. The lower stress
percentile coincided with opposite compliance changes. The current ranking
counts axial faces weighted by neighboring energy. An exchange may gain
those faces near the center of the section while losing faces farther from
the neutral axis that contribute more to bending stiffness.

For the late 3D mirrored exchange, recompute the occupied overlap across
each axial interface touched by either half of the swap. Rank connected
exchanges by the combined reduction in moment-weighted inverse overlap
inertia and inverse overlap area, using unit cells. Retain the incumbent
energy and geometric priority as a secondary weighted term. This gives
credit for face continuity at the outer fibers and accounts for the shared
effect of additions and removals at the same interface.

With the same five proposals per run on both cases and seeds 11 and 29,
predict all proposals remain feasible and at least one final 3D proposal
beats its exp_010 best compliance. Compare normalized mean best compliance
against 1.2671950552712676 and require a reduction greater than 1e-9 with
feasible results in all four runs. The first four proposals and the 2D
runs serve as controls.
