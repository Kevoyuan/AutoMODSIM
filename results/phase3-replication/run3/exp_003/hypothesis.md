# Neighborhood energy for 3D reinforcement

Exp_002 evaluated all 20 proposals. Its 3D best compliances were
0.01628440 and 0.01608619 for seeds 11 and 29. Both exceeded the earlier
exp_000 bests of 0.01427946 and 0.01519094. In exp_002, the seed-11
proposal went from 0.01628440 at step 2 to 0.01814382 at step 3,
and seed 29 improved its incumbent on only two of four exchange steps.
All these proposals used the same 0.75 volume fraction.

The incumbent algorithm uses up to two high-energy face neighbors to
score each void cell. A single high-energy neighbor can therefore rank a
cell highly even when the candidate touches little of the solid. In 3D,
estimate reinforcement value from occupied face and edge neighbors,
weighted by inverse physical distance. Shrink estimates with little
neighbor support and favor candidates with multiple face contacts.
This should favor additions that reinforce a stressed region across
several cells. Keep the initial layout, removal rule, exchange sizes,
and 2D proposals as controls.

With the same five proposals per case and seeds 11 and 29, predict
20 feasible proposals and lower mean best compliance across the two 3D
seeds than exp_002. Compare each seed's best and its number of improving
exchange proposals against exp_002. Step-0 compliance and the 2D traces
should match the parent. The controller's aggregate acceptance test
requires normalized mean best compliance below 1.3468198816628988.
