# Experiment 03: bounded local exchange instead of escalating batch sizes

Incumbent: de24b3ec90c631baee5c038fcfa29c06cfb7d63c (Experiment 02).
Development score 1.2680810654644596, 20/20 valid proposals.
The 2D trace improved with one and two exchanges, then worsened with
four and six. In 3D the four-cell exchange improved slightly, but the
last larger exchange worsened. Hypothesis: keep late moves local (1,2,1,2)
rather than exponential (1,2,4,8 with existing volume-dependent cap).
Change only the batch schedule, preserve seed construction, energy ranking,
connectivity, evaluator, budget and cases. Trade-off: smaller steps may
restrict useful exploration in 3D. Keep iff complete equal-proposal
development score improves over incumbent by >1e-9; otherwise discard.
No held-out evidence used. Interactive AI source revision, not a live
authenticated autonomous Codex run.
