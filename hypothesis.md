# Experiment 09: front-loaded paired material exchange

Retained incumbent: edb5a5691713e5fe493a5cbf07face9237303edc (Exp 05),
score 1.2583924017909056. Exp 06 and 07 removal penalties worsened results;
Exp 08 editable-material normalization tied Exp 05 with identical compliance
traces, and is discarded. The retained 2D trajectory improved most during
the two-cell exchange at step 2 (0.1475827947 to 0.1403078019), whereas
single-cell steps gave smaller gains. Hypothesis: try a paired exchange
earlier to take advantage of cooperative material moves, then a smaller
refinement; reverse the existing local schedule from 1,2,1,2 to 2,1,2,1.
Both schedules allow six requested exchanges across four post-seed proposals
and the identical FEM budget. This is a bounded schedule experiment, not a
claim that larger steps universally improve compliance.
Restore Exp 05 and change only this schedule. Keep iff complete equal-proposal
score improves over incumbent by >1e-9; otherwise discard. Preserve all
constraints, case definitions and budgets. No private FEM or held-out feedback.
Interactive AI source revision, not an authenticated Codex CLI run.
