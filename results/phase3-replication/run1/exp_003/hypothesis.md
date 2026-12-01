# Hypothesis

A spanwise tapered layout with a smooth central groove, followed by
volume-preserving exchanges guided by spatially smoothed strain energy, will
produce 20 feasible proposals and reduce normalized mean best compliance
below 1.4088021618580274 under the existing five proposals per case and seed
(11 and 29). I predict first-proposal 3D compliance below 0.020 on both seeds
and best 2D compliance below 0.1656035164 on both seeds.

The random baseline lost five proposals to disconnected solids. At 75%
volume, its two first 3D proposals reached 0.0146029 and 0.0151909. The
section-based experiment started at 0.0224119 and 0.0223162 and finished at
0.0155196 and 0.0151439. Its 2D best was 0.1675185 on both seeds, while the
earlier cellwise erosion experiment improved from 0.2722210 to 0.1524626
and 0.1522749. These traces motivate a better initial shape and reserving
later steps for energy-guided refinement.

The initial ranking retains outer bending fibers and more material near the
mounting end. It favors a smooth central cut away from the pads, with a
widthwise bias toward retaining a central web in 3D. Later steps diffuse
measured energy across face neighbors to rank adjacent void cells and give
new material priority during erosion. Exchange batches shrink with step,
and step 2 tests a steeper taper with lower energy weight. Deletions require
face connectivity throughout.

Use the controller to record every proposal's feasibility, first 3D
compliance, each 2D best compliance, and the normalized mean. Each
prediction fails if its stated threshold is missed.
