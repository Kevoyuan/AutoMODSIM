# Hypothesis

Replacing the geometric restart with greedy cross-section stiffness carving will produce a feasible best result for each development case and seed and reduce normalized mean best compliance below 1.4193887662397036 under the existing proposal limits. The primary diagnostic is whether the new step-3 proposal improves on the step-0 compliance in at least one 3D seed.

In accepted exp_001, all 20 proposals were feasible at 75% volume. Both 3D seeds peaked at step 0 near 0.015975 compliance, and their eight later proposals ranged from 0.016282 to 0.018453. The step-3 geometric restart also failed to improve either 2D incumbent. The smaller energy exchanges in exp_002 left both 3D best scores unchanged and raised the normalized mean to 1.460045480644134. This motivates using the restart to test where along the span to retain material while preserving the original initializer and exchange algorithm.

Starting from the connected domain, the restart ranks removals by the marginal increase in a cantilever surrogate. The bending term weights reciprocal centroidal section inertia by the squared distance to the tip. A second term penalizes loss of effective shear area, with more weight near mid-depth. Section properties update after each accepted removal, so repeated cuts in a weakened section become more expensive. Pad and face-connectivity constraints apply throughout.

Use the controller's existing comparison on both cantilevers and seeds 11 and 29. Compare step-3 compliance with exp_001 and with the current run's step 0, and report proposal feasibility and per-case best compliance alongside the normalized mean. The controller measures the compliance outcome.
