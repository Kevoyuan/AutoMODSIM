# Section stiffness for late 2D exchanges

In accepted exp_009, the final 2D proposal at 75% volume improved
seed 11 from 0.14297782 to 0.14151467 N·mm, but worsened seed 29 from
0.14300922 to 0.15927488 N·mm, an 11.4% increase. Seed 29's 95th-percentile
stress also rose from 20.0432 to 24.9053 MPa. This motivates testing a
smaller move that accounts for how additions and removals jointly change
the bending stiffness of each affected cross section.

At step 4, enumerate single-cell exchanges between the 2D incumbent's
face frontier and its occupied non-pad cells. Rank each exchange by the
reduction in moment-weighted inverse sectional inertia plus a smaller
inverse-area term. Recompute the centroid and inertia for each affected
section, including the combined effect when both cells share a section.
Add a preference for removing low-energy cells and adding cells beside
high-energy axial neighbors. Submit the highest-ranked connected exchange.
The sectional model uses unit cells and serves as a ranking proxy.

Under the existing five-proposal budget on both development cases with
seeds 11 and 29, predict that every proposal is feasible and the final
2D seed 29 proposal beats its entering incumbent of 0.14300922 N·mm.
The primary acceptance criterion is a normalized mean best compliance
improvement greater than 1e-9 from exp_009's 1.2737448225570083, with a
feasible result for all four runs. Steps 0–3 and both 3D runs are controls.
