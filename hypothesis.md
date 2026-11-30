# Experiment 10: ablate the geometric addition prior

Retained incumbent: edb5a5691713e5fe493a5cbf07face9237303edc (Exp 05),
score 1.2583924017909056. Exp 06-09 produced no improvements; Exp 09
front-loaded exchanges worsened both dimensions despite 20/20 valid proposals.
For the final bounded development experiment, test whether the manually
specified bending/web prior is still useful once actual strain-energy
feedback is available. The retained addition score combines neighbor
energy with 0.12 times the geometric prior. Remove that prior term only
from material addition; retain its use in seed construction and removal.
Hypothesis: observed local energy may provide a better signal than
a generic cantilever geometry prior. This is a one-factor ablation,
not an assertion that the prior is harmful.

Restore Exp 05 before applying this change. Retain all other logic,
fixed evaluator, cases, seeds, 75% volume and 20-proposal budget.
Keep iff complete equal-proposal score improves over incumbent by >1e-9;
otherwise discard. No private FEM or held-out feedback. Interactive AI
source revision, not an authenticated Codex CLI run.
This is the tenth and final development revision in the current study.
After both CI gates complete successfully, record the result and freeze
the accepted source, exact commit and SHA256; do not generate Exp 11.
Independent held-out testing must not be used to select among these revisions.
