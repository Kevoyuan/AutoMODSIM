# Experiment 07: neighborhood-aware removal cost

Retained incumbent: edb5a5691713e5fe493a5cbf07face9237303edc (Exp 05), score 1.2583924017909056.
Exp 06 spatial coupling was discarded (1.2620469268141206): 2D unchanged,
3D best worsened from 0.0141457212 to 0.0142292532. Rather than penalize
distance from the added cell, test whether the local energy neighborhood
identifies low-energy cells that support nearby loaded material.
Restore Exp 05 and add 0.10 times the existing adjacent energy proxy to
removal cost. This is a heuristic, not a proven sensitivity; it may
overprotect redundant material. No new FEM calls or case-specific rules.
Preserve addition ranking, batch size, seed construction, constraints and
fixed development protocol. Keep iff complete equal-proposal score improves
by >1e-9. No held-out evidence. Scheduled AI source revision, not an
authenticated unattended Codex CLI run.
