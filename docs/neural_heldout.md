# Independent neural algorithm evaluation

Run development first, including the four reference policies and the actual local LLM revisions. The held-out command checks evaluator and pool fingerprints, completed development budgets, source hashes and archived model output, and freezes all completed baselines and audited LLM revisions (including discarded revisions). The development winner is recorded before generating any new samples. The command never invokes an editor or updates development artifacts.

```sh
automodsim-neural-heldout --development-run runs/live-research --development-pool runs/live-pool \
  --upstream /tmp/oat --out runs/heldout
```

Two predeclared cases: long/thin 20×6×2 mm, 60% cap; short/deep 12×8×4 mm, 70% cap. These are rectangular static single-load cantilevers, not new load families. Default held-out seeds 47 and 83; the CI smoke uses 47 for cost. Sample-seed overlap with development is rejected. All frozen methods receive the same newly generated pretrained/random pools and the original per-seed FEM budget. Generation settings match development. Physical volumes are discretized to integer cells. Material and load conditions are unchanged; geometry and volume fraction vary.

Per-case best 3D compliance is divided by the full rectangular Euler-Bernoulli compliance F²L³/(3EI), with I=thickness×height³/12. The reference is analytical, not an additional FEM call. The mean is available only if every case/seed completes its charged solve budget and has a feasible design. Raw values, costs, partial results, source snapshots, new pool provenance, and per-candidate FEM evidence are archived. No algorithm is reselected on the held-out result or fed back to the editor. The workflow fails if any strategy cannot complete its budget; the saved partial results remain useful. These public, small illustrative tests are not a secret test server, a statistical guarantee, or industrial validation. The generic worker is trusted-local, not a security sandbox.

The workflow reruns development at the current revision before freezing, rather than silently accepting historical evaluator hashes. Fresh LLM output may differ from PR #8, whose results remain unchanged.
