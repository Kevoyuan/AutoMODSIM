# Experiment 02: improve the starting geometry, keep connected exchange

Parent / incumbent: a0b68f5f6b1cabbfb5d250292236eb3b618b9e10 (Experiment 01).
Experiment 01 used 20/20 feasible proposals and scored 1.2950116082434548
versus the strongest equal-proposal fixed baseline hybrid 1.2999772422131626.
But its 2D step-zero compliance was 0.23231867472242668 versus procedural
0.15172993303251428 (fixed procedural layout). Its final score improved
through all five proposals. Hypothesis: replace the seed construction with
the known feasible flange/web reference, retain the exact connected energy
exchange and fallback construction, and obtain lower final compliance without
sacrificing feasibility. This tests the initial condition, not a new physics model.

Keep iff the complete equal-proposal development score is strictly below
the incumbent by more than 1e-9; otherwise discard. Fixed cases, seeds, 75%
volume cap and five proposals per episode unchanged. No held-out evidence.
Source authored by the interactive coding assistant, not a live authenticated
external coding CLI. Do not treat development gains as proof of generalization.
