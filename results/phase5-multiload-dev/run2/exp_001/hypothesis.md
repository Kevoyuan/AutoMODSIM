# Connected pruning and energy-guided exchanges

Starting with a connected, bending-biased mask and exchanging low-energy
solid cells for void cells next to high-energy material will improve the
normalized development mean below 1.9131061693634248 by more than 1e-9
at the existing proposal limits for seeds 11 and 29. Each case and seed
should produce a feasible result. In particular, both 2D traces should
improve on the baseline proposal feasibility rate of 3/5.

The baseline lost six of 30 proposals to disconnected solids, including four
in 2D. Even at identical 75% volume, feasible 2D compliance ranged from
0.192503 to 0.439896. The two-load seed-11 trace also illustrates why material
allocation matters: the step-3 layout improved the second load relative to
step 2 (0.013853 vs. 0.017896) while worsening mean compliance (0.017652 vs.
0.013890). Pruning protects each pad and tests face connectivity at every
deletion. Its initial ranking favors transverse outer material near the
mounting end. Subsequent proposals use the incumbent's cell energy to
prioritize local volume exchanges, averaging load channels when supplied.

Compare best compliance, normalized mean, and proposal feasibility against
exp_000 using the controller's existing development protocol. The
neighbor-energy estimate for void cells is a heuristic and its effect on
compliance must be measured by the controller.
