# Two-cell bridges on the fifth proposal

Replacing exp_004's fifth proposal with a volume-neutral two-cell bridge when
one is feasible will improve the normalized mean development compliance by
more than 1e-9 from 1.5975374966158273 under the same proposal limits. I predict
that at least one multi-load seed will beat 0.01097968084266292 on step 4, with
feasible proposals throughout all six runs.

In exp_004, step 4 failed to improve the incumbent in every case and seed. It
scored 0.167805244 against 0.167282946 in 2D and 0.015689080 against 0.015684902
in 3D. In the multi-load case, the two loads rose from 0.009140406 and
0.012818956 at step 3 to 0.009277012 and 0.012936587 at step 4. Earlier
single-cell exchanges improved both 3D cases, so steps 0–3 retain their existing
proposal logic.

The single-cell addition score recognizes an opposite-face gap one cell wide.
A connected pair can reinforce a wider gap in one proposal. Rank each pair by
the weaker of its two distinct solid anchors, with a small geometric bonus.
Protect both anchors and the new cells while peeling low-priority surface
cells. Use the existing single-cell search if no pair survives peeling.

Check steps 0–3 against exp_004, then compare step 4 with the incoming best for
each case and seed. Inspect both load compliances on multi_load_dev and apply
the program's aggregate acceptance rule to the six retained best scores.
