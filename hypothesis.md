# Experiment 04: partially normalized neighbor energy for material addition

Incumbent: f311bbdc29986d889c3db940353f312d9c509b0d (Experiment 03).
Development score 1.2613779138365355, 20/20 valid proposals.
Exp 03 improved 2D best compliance from 0.1403078019 to 0.1385958751,
but 3D worsened from 0.0141866216 to 0.0142139615. The addition rule
uses the mean energy of face-adjacent occupied cells; this can prefer
an isolated high-energy neighbor over a void touching several loaded faces.
Hypothesis: use sum(neighbor energy)/sqrt(max(occupied neighbor count,1))
instead of the arithmetic mean. This gives a moderate preference to
multiple loaded contacts without using an unnormalized sum. It is a proxy,
not a proven sensitivity or physical derivative.

Change only this ranking expression, preserve seed construction, removal
ranking, batch size, connectivity, evaluator, budget and cases. Keep iff
complete equal-proposal development score improves over incumbent by >1e-9;
otherwise discard. No held-out evidence used. Interactive AI source
revision, not a live authenticated autonomous Codex run.
