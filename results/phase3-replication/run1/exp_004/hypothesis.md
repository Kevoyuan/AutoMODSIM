# Hypothesis

Connectivity-constrained repair of baseline seeds, followed by paired
strain-energy-guided cell exchanges, will yield 20 feasible proposals and
lower normalized mean best compliance below 1.4088021618580274 with the
existing five proposals per case and seed. I predict best 2D compliance
below 0.1656035164 on both seeds and retention of first-proposal 3D
compliance below 0.016 on both seeds.

The baseline lost five proposals to disconnected solids, including the
first proposal on each 2D seed. Its first 3D proposals were already strong
at 0.0146029 and 0.0151909. Experiment 001 reached 0.1524626 and 0.1522749
in 2D with energy-guided exchanges, but its 3D runs started at 0.0363216
and ended at 0.0169279 and 0.0170613. Experiment 002 also finished above
the baseline normalized mean despite making all 20 proposals feasible.
These results motivate keeping the baseline's feasible 3D starting masks
and testing measured-energy refinement from them.

Repair erodes a connected domain toward each baseline seed, checking
connectivity after every deletion and prioritizing deletion outside the seed.
An intact seed at target volume passes through unchanged. In subsequent
proposals, the maximum neighboring log-scaled energy and a contact term
rank additions. Measured energy and neighborhood energy rank donor cells.
Each trial addition stays in place while the algorithm searches for a
volume-balancing deletion that preserves connectivity. The 3D proposal at
step 2 retains a baseline exploration slot because the baseline's best 3D
seed-11 result, 0.0142795, appeared at that step.

Test through the controller on both development cases and seeds 11 and 29.
Record proposal feasibility, first 3D compliance, best compliance for each
case and seed, and normalized mean best compliance. Each prediction fails
if its threshold is missed. Controller retention still requires a feasible
result for every case and seed and a normalized improvement greater than 1e-9.
