# Architecture consolidation — research preview

The project's scope is algorithm discovery, not adding more generative models. The audit of main at 2218ab6 identified several independent research entry points and stage-specific configurations, duplicated evidence/report handling, and a legacy static report tied to the original 3D development case. The live external source-editing adapter exists but has no verified live coding-model experiment; the Qwen formula workflows are actual inference, but bounded. The original numerical development loop budgets proposals, not equal charged solves, and uses an analytical normalization; the native research loop fixes two final 3D FEM evaluations per seed. The two objectives must not be conflated.

## Unified entry points

```sh
pip install -e '.[dashboard]'
automodsim generate --case cantilever_3d --strategy hybrid --budget 5 --out runs/design
automodsim research --config configs/numerical-demo.json --out runs/unified
automodsim report --out runs/unified --html runs/another-report.html
```

The generate command is currently the existing numerical optimize path under a clearer name; it is not a new neural generator. The report HTML command reads actual evidence via the existing Plotly exporter. The old CLI and advanced experimental commands remain available.

The versioned JSON configuration avoids a new YAML dependency. Unknown/duplicate keys, ambiguous agent modes, invalid budgets and overlapping seeds are rejected. Paths are relative to the config file, output must be new, and the controller archives the resolved config and original input hash, stage status and errors in pipeline.json. No unsuccessful stage is represented as a successful run. The numerical profile preserves the original two-loop source-editing controller and runs the independent expanded held-out comparison under a matched charged FEM budget; incomplete comparison rows fail the pipeline. Its development score still uses equal proposals and is explicitly labeled as such. Editing cli.py changes the older numerical evaluator fingerprint, so historical numerical studies may need regeneration before comparison; the native fingerprints do not include cli.py.

## Native profile

Copy configs/native-demo.json and set upstream to a pinned Point-E checkout (default example assumes a sibling point-e repository). Install the documented upstream dependencies plus `.[llm,dashboard]` and optionally PhysicsNeMo. The profile uses the current fixed 10×5×4 mm, 65% dual-load problem and its verified guided/unguided/random candidate pool. It is not a general arbitrary-load neural pipeline. It generates development candidates, runs Qwen's constrained material-swap research, freezes all audited completed policies, then produces new held-out candidates (or reuses explicitly supplied existing studies) and evaluates the unchanged policies. The existing two-FEM-per-seed budget and acceptance criteria remain unchanged. No completed live policy means a failed stage, not a reference-only success.

```sh
automodsim research --config configs/native-demo.json --out runs/native
```

The optional mode replay uses development_run pointing to a completed audited native research archive, and heldout_studies pointing to one or more completed native guidance archives or a fresh upstream checkout. It explicitly does not invoke an editor; archived candidates are not fresh inference. No held-out evidence is passed into the research editor by the controller. This is not a security sandbox. The CI exercises a real numerical run and archive replay of real earlier Point-E/Qwen experiments, including new independent FEM evaluations and offline HTML exports. This is orchestration validation, not evidence that the full fresh-model pipeline has run in this CI.

## Next stages

Keep the OAT3D optional GPU adapter; do not attempt CPU sparse-kernel porting or introduce new models. Consolidate only behavior that has a tested shared contract; avoid moving protected solver and research files in bulk. Next: verify a live source-editing agent on an immutable evaluator, introduce strong conventional numerical baselines and optimized-mesh convergence, extend the native fixed-problem test across geometry/load families, then release a single reproducible research preview. No industrial safety/production claim.

The first orchestration smoke exposed a feasible-baseline failure with only two candidate proposals per development episode. The example uses five proposals and rejects any missing development winner before freezing. This changes neither evaluator nor acceptance criteria.
