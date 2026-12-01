# Weight spanwise face overlap by transverse shear

In exp_010, adding an axial face-overlap penalty to the final 3D two-exchange search produced compliance of 0.01590796 for both seeds. The corresponding final proposals in exp_009 scored 0.01667461 and 0.01596385 for seeds 11 and 29. The accepted search counts every overlapping face equally, even though transverse shear in a rectangular beam is concentrated near mid-depth.

Replace the uniform face count with a weighted overlap area. A face at normalized row depth (y) contributes (1 - 0.75y^2), with (y=0) at mid-depth. The inverse-area penalty then favors maintaining links through the shear web, while the existing section inertia term rewards flange material. This is a geometric proxy for the perforated section. The change applies to the final 3D search.

With the same proposal limits on both development cases and seeds 11 and 29, predict that at least one final 3D proposal improves on its exp_010 compliance, with a feasible best in all four runs and a normalized mean score below 1.4392543235371458 by more than 1e-9. Compare each final proposal and each run's best against exp_010. The 2D reference best is 0.16108352 for both seeds. Use the controller's full-precision values for the comparison.
