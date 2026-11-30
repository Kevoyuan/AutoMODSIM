# Native 3D autoresearch

This stacked task uses completed native Point-E guidance studies. It freezes raw XYZ points, SDF arrays, aligned density fields, masks and their hashes before research. The frozen pool includes native unguided, native guided and seeded random densities. Input manifests must match the pinned model, geometry, projection and sampling settings. Generated guidance costs and prior evaluation counts are reported separately; they are not included in the subsequent fixed FEM budgets.

Four reference strategies choose the random, unguided, guided or minimum approximate dual-axis bending-flexibility candidate and apply the same energy-ranked one-cell refinement. The optional pinned Qwen coding model receives real previous trial metrics and synthesizes two new restricted arithmetic rules, for selection and three-dimensional material exchange. It cannot change the FEM, material cap, connectivity, loads, or candidate pool. Both rules must depend on permitted features; unsafe, duplicate or incomplete policies receive no score. The source formulas, model response, checkpoint hashes, hypotheses, both FEM results and final decision are retained. The candidate score is the mean across seeds of the best mean compliance over the two independent load cases.

Every complete episode performs exactly two independent volumetric FEM evaluations (each solving two RHS). The smoke workflow uses one seed, four baseline episodes and two attempted LLM revisions (up to 12 final FEM evaluations); the CLI accepts several separately completed, distinct-seed native guidance studies. A single cell is exchanged in all three coordinate directions, with volume and connectivity rechecked. This is bounded algorithm discovery, not general Python editing, retraining, held-out evaluation or arbitrary CAD synthesis. Repeated textual formulas are discarded; different formulas are not necessarily behaviorally distinct. The official Point-E model is a generic text-conditioned prior, not an engineering-conditioned topology generator. No runtime or performance claims until real CI completes.

```sh
automodsim-native-guidance --upstream /tmp/point-e --out runs/native-guidance --seed 11 --physicsnemo-check
automodsim-native-research --study runs/native-guidance --out runs/native-research --revisions 2
```

For multiple seeds, repeat the first command with separate output folders, then pass repeated `--study` options. Numerical fixtures do not substitute for pretrained inference. The dedicated workflow requires actual native generation and at least one real Qwen policy completing the independent 3D FEM budget. This change depends on PR #13 and #12 and should not be merged before their actual verification.
