# Selection protocol

The primary objective is minimum compliance under a hard cap of 75% of allowed domain volume. This choice holds material allowance constant and permits direct stiffness comparisons. Feasibility requires a valid attached mesh, a successful physical solve and compliance with the cap. Mass, stress and displacement are reported individually.

Development runs the three development cases (`cantilever_2d`, `cantilever_3d`, and `multi_load_dev`) with seeds 11 and 29 (optionally at refined mesh spacing via `--refinement`). Five proposals per episode provide equal opportunities and a common upper bound on FEM calls. Invalid geometry consumes a proposal and zero simulations. An over-volume but mechanically valid solve consumes one simulation and cannot win. There is no credit for unsolved cases. For each case and seed retain the lowest feasible compliance. Normalize it by F²L³/(3EI), where I = width × height³/12 for the full rectangular envelope, then average the six ratios. This beam expression gives a common scale. It is not the ground truth of the continuum 3D problem. Feasible revisions need a reduction greater than 1e-9 to displace the incumbent.

The final evaluation command verifies the evaluator hashes and winning source before running a separate seed (47) on the bracket and independent-load cases. Results live outside the agent's development history. Final definitions are public and locally accessible. This is a reproducible hold-out protocol rather than a secret test server. Two final cases give descriptive transfer results only.

## Independent comparison (expanded held-out suite)

Run `toporesearch compare` after research is finished. It always includes random, coordinate (numerical), energy-guided hybrid and procedural baselines. With `--research-run`, the accepted source and original evaluator hashes are verified before adding the frozen winner as a separate strategy. An old experiment from a different evaluator revision is intentionally rejected; reproduce it from the correct checkout or rerun development at the current revision.

The expanded held-out suite includes the original bracket and independent-load cases plus a longer cantilever and wider independent-load domain, with five independent seeds (`47, 53, 67, 71, 83`) by default. These definitions are public, not a secret test server. Treat them as final evaluation cases, and do not feed their results to the development agent. The development suite is also available for controlled debugging.

Two protocols answer different questions:

- Equal proposals: each episode gets exactly B proposals, with invalid geometry still using a proposal but not charging a FEM solve.
- Equal FEM calls: the episode stops at B charged solve attempts; a finite maximum proposal count prevents infinite retries. A numerical solve failure is charged; invalid geometry is not. A multi-load candidate is counted as one FEM evaluation (one assembled system with multiple right-hand sides). If the cap or timeout prevents reaching B calls, mark the episode incomplete and do not assign an aggregate fixed-budget score.

The comparison records actual calls, proposals, feasible candidate count, completion, timing, individual compliance, normalized compliance and other physical diagnostics. An aggregate score is only available when all episodes in a strategy/mode have completed and found a feasible design. Partial best results remain inspectable but are not comparable as complete suite scores. No historical artifacts are overwritten, and the final comparison does not update the accepted algorithm.

### Freeze and replay a comparison

Use `--freeze-only` to capture a comparison's inputs without running FEM. For example, freeze a short check of the archived Phase 6 strategy on the public held-out suite:

```sh
toporesearch compare --freeze-only --suite heldout --mode fem --budget 2 \
  --max-proposals 8 --seeds 47 --refinement 1 --audit-refinement 2 \
  --strategy-file results/phase6-load-aware/run1/accepted.py --out runs/phase6-check-inputs
toporesearch compare --manifest runs/phase6-check-inputs/config.json --out runs/phase6-check
```

`--strategy-file` takes trusted local Python from an explicitly selected archive. `--research-run` instead verifies the accepted strategy against the original research ledger. Keep `config.json` with its sibling `sources/` directory. The manifest binds case definitions, seeds, budgets, both refinement settings, evaluator and strategy hashes, and the recorded Python, NumPy, SciPy, OS and architecture identifiers. Replay checks these inputs before creating a fresh result directory. Its manifest checksum detects accidental edits and provides an identifier for the frozen inputs.

With `--audit-refinement`, search and winner selection still use `--refinement`. Each saved winning mask is re-solved once, with a separate charge and time limit, and the suite score uses audited compliance. Per-episode rows retain search and audit compliance, counts and timings. If any episode fails to finish its search budget or produces no usable audit, the corresponding fixed-budget suite score is empty. `status.json` links the run state to its manifest. An interruption can be replayed into a new output directory.

The expanded suite is a small illustrative generalization test rather than proof of statistical superiority. Equal call counts do not guarantee equal wall-clock cost. Report actual resource use and do not treat a missing score as zero.
