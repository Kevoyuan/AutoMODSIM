# Progressive directional reinforcement at step 3

In exp_008, the step-3 bulk exchange raised compliance from 0.01592826
to 0.01655736 for the seed-11 3D cantilever. Its 95th-percentile stress
remained 4.39 MPa to two decimals. The step-4 directional refinement
improved on the step-3 incumbent in all four volumetric runs, including
the seed-29 multi-load run (0.01434684 to 0.01397375). All 30 proposals
were feasible. Step 3 also delivered gains in the other three volumetric
runs, so changing it trades some exploration for a smaller exchange.

Replace the 5.5% bulk exchange at volumetric step 3 with up to 3% new
material in up to three rounds. Each round reranks voids using directional
energy extrapolation and mean contact energy from surviving measured cells.
New cells contribute geometric contacts and remain locked during trimming.
Recomputing between rounds tests whether the exchange benefits from dropping
support for additions whose measured neighbors were removed earlier.

Under the same five proposals per run and seeds 11 and 29, predict that
the new step-3 proposal beats 0.015928259589252106 on the seed-11 3D
cantilever and beats exp_008's step-3 compliance in at least two of the
four volumetric runs. Predict a feasible best result in all six runs and
a reduction in normalized mean best compliance from 1.7183292393852294
by more than 1e-9. Compare the step-3 metrics directly and the final best
scores after the normal step-4 refinement, which may receive a new incumbent.
