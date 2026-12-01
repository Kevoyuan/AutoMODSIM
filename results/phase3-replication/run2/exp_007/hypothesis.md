# Net through-connection scoring for the final 3D exchange

Both 3D runs in accepted exp_003 reached 0.014113187551585582 N·mm
at step 3. Their final proposals increased compliance to 0.01458884
and 0.01459626 N·mm at the same 75% volume. The final paired exchanges
in exp_004 reduced those regressions to 0.01415310 N·mm for both seeds.
The two-cell additions in exp_006 brought both to 0.01414639 N·mm.
Neither revision improved the entering incumbent.

An exchange can create a through-connection centered on an existing
neighbor or destroy one centered away from the donor. Starting at step
4 in 3D, score each frontier addition and non-pad donor together. Use
the existing energy-informed priority difference plus the net change
in energy-weighted opposing face pairs across all affected occupied
centers. Take the highest-ranked face-connected exchange under the
volume cap. Keep the existing initialization, early 3D refinement,
and 2D proposals as controls.

With the original five proposals per run on both cases and seeds 11
and 29, predict all 20 proposals are feasible and at least one final
3D proposal improves on its entering incumbent. Compare the final 3D
proposals to exp_003, exp_004, and exp_006. The primary criterion is a
normalized mean best compliance improvement greater than 1e-9 from
1.2738852424783464 with a feasible result in all four runs. The
controller measures compliance.
