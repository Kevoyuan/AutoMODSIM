# Experiment 05: dimension-dependent energy normalization

Retained incumbent: f311bbdc29986d889c3db940353f312d9c509b0d (Experiment 03),
score 1.2613779138365355. Experiment 04 was discarded: 1.2656492486910365.
Its weaker normalization improved 3D best compliance from 0.0142139615
to 0.0141457212, but worsened 2D from 0.1385958751 to 0.1401685758.

Hypothesis: because a 3D voxel has more face-contact directions than a 2D
cell, use the mean-neighbor energy rule in 2D and the partially normalized
rule in 3D. Restore the accepted Exp 03 source first, then make this single
change. This is a post-hoc dimension-conditioned combination of observed
development outcomes, not an independent discovery or proof of transfer.
No case-name or seed-specific branches. Evaluate the unchanged development
suite, 20 proposals, same evaluator and 75% cap. Keep only if the complete
equal-proposal normalized mean improves over Exp 03 by >1e-9. Preserve
failures. No held-out evaluation or private physics. Interactive AI source
revision, not an unattended authenticated external coding-agent run.
