# Autonomous research protocol

The sequential controller starts with the random policy and gives Codex 20 revision opportunities, two development domains and seeds 11 and 29. Each revision has five proposals per case and seed. Record failed edits, incomplete rounds, parent, decision, source hash and compliance. Assess adaptation from hypotheses, code changes and subsequent physical outcomes.

Freeze the final accepted source and verify its hash before independent evaluation. Compare it with the original random heuristic and deterministic SIMP on the rectangular 3D development domain at 10, 25, 50 and 100 solve ceilings. Both density and binary solves count, so SIMP spends 24 at the 25 ceiling. Give source policies up to four proposals per allowed solve. Report actual consumption and feasibility over all binary proposals. Audit each best binary mask once on a mesh with half spacing, outside the search budget. Time search separately from the audit. Runs may share host resources.

Before observing validation outcomes, fix two new rectangular domains in study.py with changed dimensions, moduli, caps and forces, including a two-load case. Use seeds 43 and 71 and a ceiling of 25. Deterministic SIMP runs once per configuration. No tuning on these outcomes. Lower compliance is better. Compare within cases and avoid inferring population-level superiority from these few cases.

## Reproduce the live controller

Check out the repository at the source revision recorded with the study. Install the project in an environment on PATH and authenticate Codex CLI. Start from an empty run directory so the historical top-level design.py is not selected by the CLI.

```sh
mkdir -p runs/phase3-codex
cd runs/phase3-codex
automodsim research --out evidence --agent coding --iterations 21 --budget 5 --fem-budget 420 --seconds 21600 --experiment-seconds 900 --patience 21 --agent-env HOME --agent-env CODEX_HOME --agent-command automodsim-codex-editor
```

The recorded run invoked the same editor module via the environment's Python interpreter. Starting revision ab0d186, codex-cli 0.172.0 with ChatGPT authentication. Return to the repository root to run the budget and transfer study. Set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1. To reproduce numerical results from archived source separately, use a fresh output directory and the frozen strategy. A live Codex rerun can generate a different trajectory.

Each validation record includes the solve count, feasibility and measured compliance. Compact validation evidence contains the proposal trace, selected coarse binary mask and refined solve summary. Rerun the same geometry by passing its mask and case definition to automodsim.simp.convergence at level 2. SIMP feasibility counts its projected binary designs. Soft intermediate density fields do not count as binary proposals. Differences in runtimes reflect these implementations and include subprocess and evidence-writing overhead.
