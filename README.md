# AutoMODSIM

**An Autonomous Research Framework for Physics-Guided Generative 3D Design**

AutoMODSIM researches better *methods for generating designs*, rather than merely generating a single better structure. Inspired by [Karpathy's autoresearch](https://github.com/karpathy/autoresearch), it combines generative priors, differentiable mechanics, independent finite-element evaluation and bounded AI algorithm discovery. The CPU-first research preview does not train models or require a GPU for its verified flagship workflow.

[Research article](article/README.md) · [Flagship protocol](docs/flagship_demo.md) · [Architecture](docs/architecture_consolidation.md) · [Scientific limits](docs/limitations.md) · [Release readiness](docs/release_readiness.md)

## Frozen numerical algorithm research (2026-11-30)

Ten AI-authored numerical algorithm revisions (4 kept, 6 discarded) yielded
a connected material-exchange policy without adding core framework modules.
The frozen winner reduced development normalized compliance by **3.20%**
versus the strongest equal-proposal baseline. On four public held-out 3D
domains it reduced the mean by **3.67%** versus the strongest complete
baseline, with 40/40 valid proposals per protocol. At ten total FEM calls
on three supported rectangular domains, its mean was **7.66% lower than
the existing short-budget SIMP**, winning two cases and losing one.
These are small, scoped experiments, not proof of general superiority or
an authenticated autonomous Codex CLI run.

[Study report and reproduction commands](docs/connectivity_research.md) ·
[All ten revisions](research_log.md) · [Frozen source and protocol](research_freeze.json) ·
[Verified run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46519560176) ·
[Raw evidence](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46519560176/artifacts/15427310962)

## Double loop

~~~mermaid
flowchart TD
    P[Research configuration and program] --> A[Research agent: new algorithm]
    A --> G[Generate candidate geometry]
    G --> H[Physics guidance or material refinement]
    H --> V[Feasibility and independent FEM]
    V -->|Geometry and physics feedback| H
    V --> E[Matched-budget algorithm evaluation]
    E --> K[Keep or discard; archive evidence]
    K --> A
    K --> F[Freeze accepted strategies]
    F --> T[Independent held-out evaluation]
    T --> R[Offline scientific report]
~~~

The inner loop finds feasible geometry. The outer loop compares algorithms under a specified experiment protocol. The controller owns constraints and FEM evaluation; generated formulas or Python policies cannot change the evaluator through their documented interfaces. The external source-editing adapter assumes trusted code, not a security sandbox.

## Quickstart: numerical research without models

Use Python 3.12 on Linux (the minimal CPU package is also tested on 3.9). From a fresh checkout:

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e '.[dashboard]'
automodsim research --config configs/numerical-demo.json --out runs/numerical
~~~

Open `runs/numerical/report.html`. This real CPU research workflow evaluates development proposals, freezes the winner and performs independent matched-FEM comparisons. It uses no LLM, weights, credentials or training data. Always choose a fresh output directory.

## Flagship: real native 3D model research

Follow the [flagship installation and execution guide](docs/flagship_demo.md) to install CPU PyTorch, the pinned Point-E repository and the optional model/report dependencies.

~~~sh
automodsim research --config configs/flagship-demo.json --out runs/flagship
~~~

The fixed 3D dual-load problem uses a generic pretrained Point-E prior, differentiable soft elasticity guidance, live local Qwen material-swap discovery, independent binary FEM and held-out candidate generation. The [fresh CPU run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46403819521) completed all stages without archive replay or model training. [Download actual evidence and report](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46403819521/artifacts/15372282058) (GitHub login and artifact retention may apply).

## What the experiments found

| Research question | Verified result |
| --- | --- |
| Can a pretrained native 3D prior be evaluated independently? | Yes — 4096 Point-E points, native SDF, connected binary geometry, dual-load FEM. |
| Can physics guide generation? | On development seed 11, guided Point-E improved mean compliance by 17.13%; the benefit persisted at finer mesh. On seed 47, guidance was worse than unguided generation. |
| Can a live agent discover new design strategies? | Three Qwen revisions completed the flagship development experiment; the best improved the reference by 0.61% on seed 11. It did not beat the strongest held-out reference. |
| Is the physical ranking mesh independent? | No. 23 archive selections (19 unique masks, 57 solves) were audited at 1, 0.5 and 1/3 mm; fine-grid convergence was not established. |
| Do generated Python policies transfer? | A frozen bounded Qwen Python policy matched the human reference on two new rectangular load/geometry cases, with no established additional advantage. |
| Is SIMP competitive? | A conventional filtered SIMP baseline is implemented; the very short comparison budgets do not establish general superiority of any method. |

Read the [full article](article/README.md) for precise cases, units, negative results, budgets and source evidence. Each quoted improvement is local to its stated experiment, not a universal model performance claim.

![Original numerical study: mesh, displacement and stress](results/study/fields.png)

## Core interfaces and optional backends

| Interface | Role |
| --- | --- |
| `automodsim generate` | Numerical geometry optimization |
| `automodsim research --config` | Unified research workflow |
| `automodsim report --html` | Offline report from recorded evidence |
| [OAT](docs/pretrained_generation.md) | Verified engineering-conditioned 2D diffusion and explicit 3D extrusion |
| [Point-E](docs/native_3d_generation.md) | Verified generic native 3D generation |
| [PhysicsNeMo](docs/physicsnemo_integration.md) | Implicit geometry meshing and independent volume measurement |
| [Physics guidance](docs/native_3d_guidance.md) | Verified differentiable soft mechanics during native generation |
| [SIMP](docs/simp_baseline.md) | CPU conventional topology optimization |
| [Live source discovery](docs/live_source_discovery.md) | Bounded multi-statement Python generated by real Qwen |
| [Official OAT3D](docs/oat3d_official_adapter.md) | Optional GPU adapter; CPU BNG conditions verified, neural inference unverified |

Existing specialist commands remain available. See [evaluation protocol](docs/evaluation_protocol.md), [external coding agent](docs/agent_interface.md), [engineering request format](docs/engineering_3d_interface.md), [offline viewer](docs/research_dashboard.md) and [historical prototype](docs/legacy.md).

## Scope

AutoMODSIM is research software for small linear-elastic beam-like domains. It does not certify stress, fatigue, buckling, manufacturability, industrial performance or arbitrary engineering boundary conditions. Mesh convergence and stable LLM superiority are open research questions. OAT3D CPU porting is outside this preview; full OAT3D inference is not claimed. Optional pretrained checkpoints are external and subject to upstream terms. No weights are bundled. Original code is [MIT-licensed](LICENSE).

