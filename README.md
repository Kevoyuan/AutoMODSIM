# AutoMODSIM

AutoMODSIM lets a researcher change an engineering design algorithm and measure what that change buys under a fixed simulation budget. A CPU solver turns occupied pixels or voxels into a physical mesh, applies the prescribed loads, and returns displacements and stresses. A controller keeps the algorithm revision only when its feasible designs improve performance across the development suite.

A forward model answers “how will this part respond?” Here the inner question is “where should material go?” The outer question is “which search procedure finds better layouts with five proposals?” The repository follows Karpathy's separation of a human research brief, mutable source and a fixed experiment harness. [autoresearch](https://github.com/karpathy/autoresearch)

## CPU quickstart

From the checkout, on Linux or macOS with Python 3.12:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e '.[visualization]'
automodsim demo --out runs/my-demo
```

The last command runs both loops, saves the winning algorithm, writes the research journal and renders the figures. Install just the project for a NumPy/SciPy-only run. Use a fresh output directory for each run. The demo runs without credentials, network calls, model weights, training data or a GPU. The reference study used Matplotlib 3.9.4.

```mermaid
flowchart LR
 P[Human research program] --> A[Heuristic or coding agent]
 A --> S[Candidate algorithm source]
 S --> G[Propose binary geometry]
 G --> F[Geometry checks and FEM]
 F -->|Best mask and strain energy| G
 F -->|Fixed case and seed results| D[Compare algorithms]
 D --> M[Archive decision and accepted source]
 M --> A
```

## Design research and algorithm research

| Command | Result |
| --- | --- |
| `automodsim prepare` | Print benchmark geometry and material definitions |
| `automodsim benchmark --case cantilever_3d --out runs/solid3` | Solve the fully solid reference and save mesh and fields |
| `automodsim optimize --case cantilever_3d --strategy numerical --budget 20 --out runs/num` | Optimize one design with a bounded coordinate search |
| `automodsim research --agent heuristic --iterations 5 --fem-budget 100 --out runs/research` | Compare algorithm revisions across cases and seeds |
| `automodsim report --out runs/research` | Plot fields, convergence, decisions and costs from saved results |
| `automodsim validate --out runs/research` | Apply the frozen winner once to the original final suite |
| `automodsim compare --research-run runs/research --out runs/comparison` | Compare the frozen winner and four baselines on expanded held-out cases with matched proposal and FEM-call budgets |
| `automodsim check-integrations` | Attempt a PhysicsNeMo-Mesh CPU volume check and report optional model status |
| `automodsim-implicit --out runs/implicit` | Optional native 3D PhysicsNeMo mesh-to-FEM candidate study |
| `automodsim-implicit-research --out runs/implicit-research` | Optional autonomous ellipse-search strategy research on two 3D implicit domains |
| `automodsim-implicit-research --family composite --out runs/composite-research` | Research search algorithms for combinations of disjoint void primitives |

The inner search can sample random candidates, use a fixed procedural geometry, poll coordinate directions, or refine a sampled design using FEM cell energy. The deterministic outer agent switches search algorithms, records a hypothesis, and compares results. A terminal coding agent can replace the entire proposal function in a temporary workspace and receives actual per-proposal development metrics and failures. The optional `automodsim-codex-editor` CLI adapter is available for authenticated Codex installations; a live model-driven experiment remains unverified. The initial strategy lives in the checkout's design.py. [Research brief](program.md) · [Coding-agent interface](docs/agent_interface.md)

## Optional pretrained neural generation

The inference-only OAT adapter uses official pretrained diffusion/autoencoder checkpoints, archives raw topology fields, and evaluates projected 2D and extruded 3D geometries with the existing FEM solver. It can independently cross-check the 3D mesh volume using PhysicsNeMo. This is a separate neural backend; no weights or training data are bundled. Actual CPU inference was verified on Linux ([run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46313501640)). The first sample was worse than random after projection. The new `automodsim-neural-research` command investigates candidate ranking and FEM feedback on a shared frozen pool; its own runtime evidence is in the dedicated integration workflow. [Installation, provenance and limits](docs/pretrained_generation.md).

## Fair comparison protocol

```sh
automodsim research --out runs/frozen
automodsim compare --research-run runs/frozen --suite heldout \
  --mode both --budget 5 --max-proposals 25 --out runs/heldout
```

All four built-in strategies and the optional accepted algorithm receive the same case/seed pairs. Proposal-matched runs charge every proposal, while FEM-matched runs stop at the same charged solve count, subject to a finite proposal cap. Incomplete runs and cases without feasible designs are not credited with an aggregate score. The comparison saves source snapshots, per-case traces, best geometries and JSON/TSV summaries. Historical research runs must be reproduced at the current revision before comparison because their evaluator hashes differ. [Protocol](docs/evaluation_protocol.md)

## What the reference run found

Each revision received five proposals per case/seed on the plane-stress 2D cantilever and volumetric 3D cantilever. Both used 75% volume caps, two fixed seeds and distributed end loads. The outer score averages dimensionless compliance, with lower scores preferred. The fully solid calibration bodies exceed the volume cap.

| Algorithm revision | Suite score | Feasible proposals | FEM calls | Decision |
| --- | ---: | ---: | ---: | --- |
| Initial random search | 1.40880 | 15/20 | 15 | Keep |
| Coordinate search | 1.31726 | 14/20 | 14 | Keep |
| Random starts with energy-based material swaps | 1.29998 | 16/20 | 16 | Keep |
| Fixed procedural section | 1.32485 | 20/20 | 20 | Discard |
| Random search replay | 1.40880 | 15/20 | 15 | Discard |

The winning algorithm lowered the aggregate score by 7.72% from the starting algorithm. Coordinate search produced the lowest 3D development compliance on both seeds. The frozen winner reached 0.034438 N mm on the stepped mounting bracket and 0.019467 N mm mean compliance under two independent 3D loads. Development used 80 FEM calls. Final assessment used six. [Per-case evidence](results/study/history.json) · [Held-out assessment](results/study/final/summary.json)

![Winning 3D design, tetrahedral mesh, displacement, stress and convergence](results/study/fields.png)

![Algorithm decisions, best score and cumulative simulations](results/study/research.png)

## Reproduce and inspect

```sh
python -m unittest discover -s tests -v
python evaluate.py cantilever_3d results/study/exp_002/cantilever_3d_11/best.npz
```

NPZ archives contain points, actual simplex connectivity, element-to-voxel indices, mask, displacement vectors, strain, stress, von Mises values and cell energy. The report reconstructs the exterior faces of the solved tetrahedra. Each experiment retains its source, parent, metrics, trial traces, errors and decisions. The historical two-dimensional 192-cell benchmark has its own entry point and score. [Historical demo](docs/legacy.md)

## Scope and evidence

The CPU solver covers static, small-strain isotropic elasticity. Its regular voxel grid limits feature resolution. The optional PhysicsNeMo 2.3.0 CPU implicit mesh-to-FEM workflow passed on Linux ([verified run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46304042650)); macOS installation previously failed building NVTX. The separate implicit autoresearch command adds fixed-budget strategy selection over ellipse parameters, with its own optional integration tests. See [the geometry integration guide](docs/physicsnemo_integration.md) for the actual verification status. The TopoDiff bridge accepts aligned 2D density fields. Upstream pretrained inference and native 3D generation remain unverified. A useful next experiment would test the frozen algorithms on finer meshes and additional load positions. [Integration feasibility](docs/technical_feasibility.md) · [Limitations](docs/limitations.md)

[Technical article](article/README.md) · [Implementation and test report](docs/implementation_report.md) · [Architecture](docs/architecture.md) · [Numerical methods](docs/numerical_methods.md) · [Benchmarks](docs/benchmark_design.md) · [Sources and licensing](docs/references.md)

Original repository code is released under the [MIT License](LICENSE).

## Live LLM algorithm discovery (optional)

The local CPU coding-model editor proposes new ranking and material-swap formulas from actual FEM evidence. A restricted compiler produces strategy source, and the existing controller accepts or rejects it against the fixed reference suite. No API key, training or GPU is required by this optional path. See [the live research protocol](docs/live_llm_discovery.md) and its workflow for actual execution status.

The optional live CPU workflow completed two real LLM-generated algorithm evaluations in PR #8 ([logs](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46320688212)); neither improved on the best human-authored hybrid. The next `automodsim-neural-heldout` command freezes development algorithms and compares them on independent geometry/seed pools. [Protocol](docs/neural_heldout.md).

## Optional physics-guided sampling

The new `automodsim-guided-oat` experiment introduces differentiable soft-density 2D elasticity into frozen OAT DDIM sampling and independently evaluates the final projected 3D designs. See [protocol and runtime limits](docs/physics_guided_sampling.md).

## Autonomous sampler discovery (optional)

The verified physics-guided OAT experiment improved mean projected 3D compliance by 11.38% over unguided OAT in a two-seed study, at higher sampling cost ([run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46326331786)). The next `automodsim-sampler-research` experiment uses a local coding LLM to invent state-dependent guidance and volume-penalty formulas under matched physical-call budgets. [Protocol](docs/autonomous_sampler.md).

## Native 3D neural generation (experimental)

The optional `automodsim-native-3d` bridge connects official Point-E 3D point diffusion and neural SDF prediction to full three-axis voxel projection, two-load volumetric FEM and optional PhysicsNeMo volume measurement. This is a generic shape prior rather than an engineering-conditioned generator. [Verified original CPU workflow](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46381056598) and [protocol](docs/native_3d_generation.md).

## Scientific evidence explorer and research article

Export recorded 3D FEM fields, native SDF slices and research histories into a standalone interactive HTML viewer: `pip install -e '.[dashboard]'`, then `automodsim-dashboard --run runs/native-guidance --out runs/dashboard/index.html`. See [viewer protocol](docs/research_dashboard.md) and [technical research article](article/README.md) for verified CPU experiments, including negative results and current limitations.

The experimental `automodsim-native-research` controller uses archived genuine native guided/unguided fields, matched volumetric FEM budgets, and actual local LLM formula attempts. See [protocol and original failures](docs/native_3d_autoresearch.md); the repaired live workflow subsequently passed.

## Engineering 3D generator interface

The optional `automodsim-engineering-3d` command exports an explicit physical condition packet and offers a common backend/independent FEM contract. The verified generic Point-E prior requires `--allow-generic`; OAT3D has a separate official GPU adapter with CPU conditioning preflight; actual neural inference remains unverified. [Interchange format and model status](docs/engineering_3d_interface.md).

Native 3D focused Qwen material-swap research completed three real model-generated policies and 14 total FEM evaluations; the best improved the reference by 0.61% on one development seed ([run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46388201280)). `automodsim-native-heldout` freezes those audited policies and evaluates fresh seed pools without invoking an editor. [Protocol](docs/native_3d_heldout.md).

## Official OAT3D adapter (experimental)

The official engineering-conditioned OAT3D source has been located. `automodsim-oat3d preflight` exports native conditions and runs the upstream NumPy BNG field; `automodsim-engineering-3d --backend oat3d` invokes official CUDA inference in a separate environment with checked local weights. See [CPU/GPU protocol and limitations](docs/oat3d_official_adapter.md). No verified full CPU OAT3D diffusion or actual OAT3D neural result is claimed.

## Research preview: reproducible end-to-end entry point

Install the optional dependencies and use the versioned config to run the numerical or native-3D profile. The native live profile executes actual pretrained Point-E generation, Qwen material-swap research, frozen held-out evaluation and an offline HTML report. It does not retrain models and does not require OAT3D. See [flagship protocol](docs/flagship_demo.md) and [consolidation](docs/architecture_consolidation.md).

Scientific results now include [matched fine-mesh verification](docs/fine_mesh_comparison.md), [frozen numerical source transfer](docs/cross_problem_validation.md), and a [conventional SIMP reference](docs/simp_baseline.md). The article reports the actual negative findings; no stable LLM superiority or mesh convergence has been established.
