# Paired longitudinal reinforcement in the 3D cantilever

At 75% occupancy, accepted exp_009 reduced 3D compliance from
0.015513241 to 0.014149794 on seed 11 and from 0.015593919 to 0.014190166
on seed 29. Each follow-up improved compliance, including the final proposal,
and all 20 proposals across both dimensions were feasible. Exp_010 reproduced
those traces with a wider single-cell exchange search. Exp_011 changed the
3D energy reward and finished at 0.014347126 on both seeds.

A pair of adjacent cells in the longitudinal direction can create a new
load-bearing face that neither addition creates by itself. I hypothesize that
evaluating that joint contribution will make the 3D follow-ups more productive.
After the usual 3D exchange batch at the volume cap, rank longitudinal pairs
by their joint cut and web cost with the existing energy reward. For the eight
best pairs, try combinations of the eight cheapest eligible removals, using
the marginal cost after the first removal. Apply the best face-connected
exchange whose combined score improves the surrogate. Each proposal still
returns one mask for controller evaluation.

With the existing five proposals per case and seeds 11 and 29, predict that
mean best 3D compliance falls below the exp_009 mean of 0.01416997975129651,
with matching opening scores and matching 2D traces. Compare the follow-up
compliances at matching steps and check all four runs for feasibility. The
controller retains the revision only if its normalized mean improves over
1.3148525330887781 by more than 1e-9 and every run yields a feasible result.
