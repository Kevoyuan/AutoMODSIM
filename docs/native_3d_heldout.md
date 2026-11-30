# Native 3D frozen-policy seed hold-out

The successful native autoresearch run [46388201280](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46388201280) evaluated four fixed references and three valid Qwen revisions (14 FEM evaluations total). Its winning formula was `(remove_energy + add_energy) * abs(distance - 1)` with mean best compliance 0.030128647386049125 N mm, versus 0.030313943388854857 N mm for the best human reference. This 0.61% improvement is a single development seed, not evidence of generalization.

The freeze command validates the original archived evaluator fingerprints, per-revision metrics, normalized policy hashes, model response provenance, budgets and winner. It freezes all seven completed policies, including discarded ones, before held-out generation. The original source run remains unchanged. The compare command reuses the same model/checkpoint/sampling settings but rejects overlapping seeds and evaluates on new native guided/unguided/random density pools. Each policy has two independent volumetric FEM evaluations per seed; a missing or incomplete episode cannot receive an aggregate score. The development winner remains fixed, and no editor is called during comparison. The CI uses seed 47 for CPU cost; more distinct seeds can be supplied as repeated study paths. This is a new-seed test on the same physical problem, not an independent geometry or load-family test. Prior generation costs are separate. No runtime outcome is claimed before CI succeeds.

```sh
automodsim-native-heldout freeze --development-run runs/native-research --out runs/frozen
automodsim-native-guidance --upstream /tmp/point-e --out runs/heldout-guidance --seed 47 --steps 8 --guide-calls 2 --physicsnemo-check
automodsim-native-heldout compare --frozen runs/frozen/frozen.json --study runs/heldout-guidance --out runs/heldout
```

The CI reads the original real experiment artifact rather than re-running Qwen or hand-transcribing formulas. Artifacts are subject to GitHub retention. The three model-free tests check seed isolation, settings/provenance matching and incomplete score handling; actual new-seed generation is verified separately. Hashes provide reproducibility checks, not a tamper-proof security boundary.

## Current provenance requirement

Current native study ingestion requires CR-004-verified Point-E and CLIP metadata matching the trusted manifests (CR-009). Legacy studies and frozen runs remain historical evidence; replay them at their original source revision (for the release baseline, `v1.0.0-rc.1`). Do not fabricate missing verification fields or migrate hashes. Metadata checks are not signatures or a proof that a particular archive is authentic.
