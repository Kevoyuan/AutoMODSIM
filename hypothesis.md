# Experiment 01: connected energy-guided material exchange

Base: ab0d186 (rc.2 validated, not published).
Prior development evidence: results/study/exp_002, best normalized mean 1.2999772422; 16 FEM calls out of 20 proposals. Two invalid disconnected proposals on each 2D seed. Coordinate baseline also had invalid 3D proposals.

Hypothesis: build a connected feasible seed by connectivity-checked material removal, then exchange cells based on observed energy and neighboring energy, preserving face connectivity during each removal. This is a new algorithm implementation, not a call to a predefined strategy. No private FEM.

Acceptance: under the fixed development cases and seeds, compare mean normalized compliance with the strongest reproduced baseline, and track actual FEM charges and validity. Report equal-proposal and equal-FEM results separately. Do not inspect held-out results until the algorithm is frozen. A single development win is not proof of generalization or novelty in the literature.

Execution: source authored by the interactive coding assistant based on prior experiment traces; existing protected research CLI evaluates the candidate. This is not a live authenticated Codex CLI session or an unattended multi-round external-agent demonstration. Keep the workflow on this research branch only, never modify the validated release candidate.
