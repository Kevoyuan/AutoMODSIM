# Section-preserving axial exchanges in late 2D refinement

In accepted exp_003, all 20 proposals were feasible at 75% volume. The final
2D proposal improved seed 11 from 0.14297782 to 0.14151467 N·mm, while seed 29
rose from 0.14300922 to 0.15927488 N·mm. Exp_005's shared-face section surrogate
reduced the seed-29 regression to 0.15097233 N·mm, but its final proposal also
regressed for seed 11, and the normalized mean best rose to 1.2772609293310937.
The three later 3D exchange experiments left the accepted best score unchanged.

Test whether a single within-section exchange ranked by net energy-weighted
axial face support can improve late 2D refinement. At step 4 and later,
pair each frontier addition with each non-pad donor at the same spanwise
coordinate. This preserves the occupied count of each section. Rank by the
existing energy-informed priority difference plus 0.15 times the axial
support gained minus the support lost. Each axial face contributes one plus
the neighboring incumbent cell's log-scaled energy. The endpoints of a
same-section swap share no axial face, so their axial gains and losses can
be evaluated directly on the incumbent. Submit the highest-ranked connected
exchange. Use the accepted initialization, early 2D steps, and 3D path.

Under the original five-proposal limit, test both development cases with
seeds 11 and 29. Predict all 20 proposals remain feasible and the final
2D proposal for seed 29 beats its entering incumbent of 0.143009223096981
N·mm. Compare the final 2D proposals against their entering incumbents and
the corresponding exp_003 proposals. The primary criterion is a normalized
mean best compliance improvement greater than 1e-9 from exp_003's
1.2738852424783464, with a feasible result in all four runs.
