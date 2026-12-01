# Test a two-cell reinforcement patch in the final 3D proposal

In accepted exp_008, the final single-cell interface exchange reduced 3D
compliance from 0.015828403 to 0.015828086 for seed 11 and from 0.016473987
to 0.016246359 for seed 29. Both final proposals occupied 75% of the domain.
Exp_009 improved the third proposal over its preceding incumbent for seed
29 in both cases, yet its normalized mean rose from 1.5597641324 to
1.5723237470. Testing a change in the final slot avoids changing the
incumbent used by any later proposal.

At step 4 in 3D, try filling two face-adjacent void cells as a unit.
Rank pairs by the strongest geometric mean of compressed strain energies
across distinct occupied anchors, one per added cell. This permits a short
reinforcement whose individual cells each have only one occupied face.
Fund it with low-energy boundary removals, using the larger of each donor's
own and neighboring mean energy as its cost. Preserve all pads and patch
anchors, reject disconnecting removals, and avoid adjacent donors to limit
local thinning. Fall back to the existing interface exchange if no pair
can be funded.

Under the same five proposals per run on both cases and seeds 11 and 29,
predict that all 20 proposals remain feasible, at least one final 3D
proposal uses the patch and beats the corresponding exp_008 final best,
and normalized mean compliance improves on 1.5597641324075944 by more
than 1e-9. Compare each final best and its preceding incumbent to exp_008
to detect any lost improvement. Compliance is measured by the controller.
