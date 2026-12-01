# Reconnect sampled components before trimming

Exp_004 produced 20 feasible proposals and a normalized mean of
1.611633364325373. Its disconnected samples repaired by pruning the full
domain were weak. In 2D seed 11, repaired steps 0 and 1 scored 1.436503 and
1.426524 versus the run's best of 0.192503. The repaired 3D seed 29 step 2
scored 0.069382 versus the run's best of 0.017240, all at the same volume
fraction of 0.75. Pad connectivity alone permits layouts with high compliance.

Test whether joining sampled components with paths that minimize the number
of added cells retains more of the sampled geometry and improves compliance.
Start in the pad-bearing domain component and repeatedly connect the nearest
remaining sampled or pad component, charging one for each unsampled cell on
the path. Trim the connected result to budget, protecting pads and checking
connectivity after each removal. Prefer sampled cells and locations with
sampled neighbors. When room remains, grow from the solid boundary, favoring
shared faces. Keep the existing feasible samples and step-3 energy exchange
logic. Any change in the best design may change the input to that exchange.

With the same five proposals per run on both cases and seeds 11 and 29,
predict 20 feasible proposals and lower compliance on at least four of the
five steps repaired in exp_004. Compare those steps individually. Also predict
that at least one repair beats its exp_004 run best and that the normalized
mean falls below 1.611633364325373 by more than 1e-9. Compare the four final
bests against 0.1925030241771265 for both 2D seeds, 0.015828403292369973 for
3D seed 11, and 0.01724015812871304 for 3D seed 29.
