# Local implementation report (historical 0.2.0 prototype)

This report preserves the original local prototype evidence, including then-unavailable integrations. For subsequent verified GitHub workflows and current limitations, see the [research article](../article/README.md) and [release readiness](release_readiness.md).

## Delivery and verification order

1. Inspected the existing cantilever-v1 checkout and the related public implementations. Kept the original demo and tests. Recorded upstream revisions and license metadata in source-audit.md.
2. Implemented regular-grid geometry, plane-stress triangles and volumetric tetrahedra. Solved four solid references, checked a manufactured strain field and analytical axial deformation, then checked reactions, energy and mesh refinement.
3. Implemented random, procedural, coordinate and energy-based search. Ran the single-case design entry points and the fixed development suite with local source snapshots, keep/discard, finite budgets and a deterministic agent.
4. Tested the optional adapters separately. Mesh installation failed at an upstream binary dependency. The density projection passed on a procedural input. The pretrained and native 3D milestones remain open.
5. Froze the winner, ran the bracket and independent-load assessments, exported actual fields and rendered the research figures. Packaged the CLI and exercised the wheel separately. The CI definition is included; CI was not run on GitHub.

## Commands executed

These commands are relative to the checkout. Generated directories must be fresh on a rerun.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy==1.26.4 scipy==1.13.1 matplotlib==3.9.4
uv pip install --python .venv/bin/python -e .
.venv/bin/automodsim demo --out results/study
.venv/bin/automodsim validate --out results/study
.venv/bin/python evaluate.py cantilever_3d results/study/exp_002/cantilever_3d_11/best.npz
.venv/bin/automodsim optimize --case cantilever_3d --strategy numerical --budget 5 --out runs/cli-numerical
.venv/bin/automodsim optimize --case cantilever_3d --strategy random --budget 5 --out runs/cli-random
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/automodsim check-integrations
uv build --wheel --out-dir /tmp/automodsim-wheel
.venv-wheel/bin/automodsim demo --out runs/wheel-test --iterations 2 --budget 3
.venv/bin/automodsim research --out runs/repeat-study
```

A second complete development run matched the five decisions, every case score and all saved best-field arrays exactly. A wheel-only environment with NumPy and SciPy also ran the demo from an empty working directory. The solid benchmark command was run separately for all four cases. The study's fixed decisions, 80 development calls and complete per-case traces are in results/study. The recorded test suite ran 16 tests: 15 passed and one optional PhysicsNeMo smoke test skipped because its dependency was unavailable. [Test output](../results/tests.txt) · [Study ledger](../results/study/results.tsv)

## Measured outcomes

| Measurement | Outcome |
| --- | --- |
| Development baseline / best normalized compliance | 1.40880216 / 1.29997724 |
| Development experiments and failures | 5 revisions; 3 kept including baseline, 2 discarded; 20 disconnected masks out of 100 proposals |
| Computational cost | 80 development FEM calls; 6 additional held-out calls; four independent full-solid reference solves |
| Winning 3D design at seed 11 | 0.01434613 N mm compliance, 150 mm³, 0.000405 kg, 0.00153055 mm maximum displacement, 4.19113 MPa stress p95 |
| Conventional numerical baseline, same 3D seed | 0.01421952 N mm, 4 FEM calls out of 5 proposals |
| Held-out bracket / mean two-load compliance | 0.03443791 / 0.01946679 N mm |
| Rejected algorithms | Fixed procedural section scored 1.32484730; repeated random sampling scored 1.40880216. Both retained as evidence. |

The fully solid 3D reference gives lower compliance with more material and is infeasible under the design cap. The numerical baseline beats the hybrid on both 3D development seeds. The English article gives individual results, runtime and interpretation. [Article](../article/README.md)

## Dependencies, limits and remaining work

The CPU core and plotting ran on Python 3.12.13, NumPy 1.26.4, SciPy 1.13.1 and Matplotlib 3.9.4. NumPy/SciPy suffice for the numerical run. The optional installation used a separate environment and attempted `uv pip install --python .venv-nemo/bin/python 'nvidia-physicsnemo>=2'`. Resolution selected 2.3.0. Building NVTX 0.2.17 on macOS failed with compiler exit 69 because Xcode license acceptance is pending. The system license state was left to the host owner.

The original 2D TopoDiff sampler has CUDA-specific conditioning operations. Checkpoint redistribution rights and compatibility with NVIDIA's implementation remain unresolved. No checkpoints were loaded, no GPU results are reported, and no paid LLM was used. The next integration milestone needs a successful real mesh operation in a compatible environment. A pretrained generation milestone needs authorized weights and a verified upstream inference case. The physical claims are limited to small, linearly elastic voxel benchmarks. The current process isolation assumes trusted code. [Feasibility](technical_feasibility.md) · [Scientific and security limits](limitations.md)
