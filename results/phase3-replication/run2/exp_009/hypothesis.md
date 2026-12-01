# Widthwise mirror exchanges in late 3D refinement

In accepted exp_003, both 3D seeds entered step 4 at 0.014113187551585582
N·mm. Their final proposals rose to 0.01458884 and 0.01459626 N·mm at
75% volume. Exp_007's through-connection scoring reduced both final
values to 0.01412962 N·mm, still above the entering incumbent. These
traces motivate trying a coordinated move across the beam width under
the same proposal limit.

When the 3D domain and pads are reflection-symmetric across the width,
enumerate exchanges of whole reflection groups from the incumbent and
its void. Prefer two-cell groups so an exchange reinforces both sides
and preserves any existing widthwise symmetry. Rank equal-size exchanges
by net energy-informed priority and net energy-weighted axial face
support incident to the exchanged cells. Evaluate gained support on the
exchanged geometry and submit the highest-ranked connected move of the
preferred size. Apply this at step 4, with the accepted refinement as
fallback. The 2D and earlier 3D proposals provide controls.

Test both development cases with seeds 11 and 29 using five proposals
per run. Predict all 20 proposals remain feasible and at least one final
3D proposal improves on its entering incumbent. The primary criterion
is a normalized mean best compliance reduction greater than 1e-9 from
1.2738852424783464, with a feasible result in all four runs. Compare both
final 3D compliances against exp_003 and exp_007 using controller results.
