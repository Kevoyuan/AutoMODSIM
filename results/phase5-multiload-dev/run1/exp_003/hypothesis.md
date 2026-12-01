# Reinforce two stressed contacts in the final exchange

At step 4, ranking additions by both mean neighbor energy and second-highest
neighbor energy will improve the step-4 compliance over exp_002 in at least
two of the four 3D and multi-load development runs, and reduce normalized
mean best compliance below 1.7417018055693196 by more than 1e-9. All six
runs should produce feasible designs.

All 30 exp_002 proposals were feasible at 75% volume. Its small final
exchange improved on the incumbent in four runs, but cantilever_3d seed 11
rose from 0.015928260 to 0.015956252 and multi_load_dev seed 29 rose from
0.014346842 to 0.014477595. For that multi-load proposal the second load's
compliance rose from 0.018616256 to 0.018882979 while the first load improved
slightly. These traces motivate changing the placement of late additions
while keeping the exchange size fixed.

For each paired swap, blend the existing mean energy of measured face
neighbors equally with the second-highest energy among face neighbors.
A cell with only one measured positive-energy neighbor receives zero for
the second term. This gives more weight to additions supported by two
stressed neighbors, which may help transfer load between them. The face
contact bonus, seeded tie-breaking noise, removal ranking, connectivity
checks, and steps 0 through 3 are carried over from exp_002.

Compare step-4 compliance and final best compliance with exp_002 on the
same development cases and seeds 11 and 29 with the same five proposals
per run. Record geometry rejections and apply the program's acceptance
rule. Controller FEM results will test whether the ranking improves load
transfer.
