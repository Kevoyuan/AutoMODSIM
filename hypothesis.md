# Experiment 08: editable-material energy normalization

Retained incumbent: edb5a5691713e5fe493a5cbf07face9237303edc (Exp 05),
score 1.2583924017909056. Exp 06 spatial removal penalty and Exp 07
neighborhood removal penalty were discarded, scores 1.2620469268141206
and 1.2670957844570827 respectively. Both used all 20 feasible proposals.
Rather than add another removal penalty, test the energy normalization
assumption. The incumbent divides every energy value by the global maximum,
which may be located on a protected support/load pad. If pad peaks dominate,
the geometric prior can outweigh differences among editable cells.
Hypothesis: scale by the maximum occupied non-pad energy, clipping
normalized values at one (only protected cells can exceed this scale).
This changes one normalization rule for both addition and removal; it
may suppress useful boundary energy information. Pad dominance is a
hypothesis, not a measured fact from the available compliance traces.
Restore Exp 05; preserve all other logic, fixed evaluator, cases, seeds,
volume and proposal/FEM limits. Keep iff complete equal-proposal score
improves by >1e-9; otherwise discard. No private FEM or held-out feedback.
Interactive AI source revision, not an authenticated Codex CLI run.
