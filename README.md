# AutoMODSIM

**An Autonomous Research Framework for Physics-Guided Generative 3D Design**

AutoMODSIM researches better *methods for generating designs*, rather than merely generating a single better structure. Inspired by [Karpathy's autoresearch](https://github.com/karpathy/autoresearch), it combines generative priors, differentiable mechanics, independent finite-element evaluation and bounded AI algorithm discovery. The CPU-first research preview does not train models or require a GPU for its verified flagship workflow.

[Research article](article/README.md) · [Flagship protocol](docs/flagship_demo.md) · [Architecture](docs/architecture_consolidation.md) · [Scientific limits](docs/limitations.md) · [Release readiness](docs/release_readiness.md)

## Current status and roadmap

The latest validated release candidate is [rc.2 commit ab0d186](https://github.com/Kevoyuan/AutoMODSIM/commit/ab0d186feb92f4cade9eb57ed82e8164469c72a5). All four final CPU, PhysicsNeMo, package audit and fresh flagship workflows passed. It is not a published release at the time of this update. The rc.2 [fresh flagship evidence](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46462942897/artifacts/15401706714) records three completed local Qwen formula revisions, fourteen development FEM calls and a development winner that did not outperform the strongest held-out reference.

The v1.1 development direction is **autonomous algorithm research**, not additional generative-model adapters. The first experimental milestone is a [resumable external coding-agent campaign](docs/autonomous_campaign.md): frozen development protocol, an explicit shared FEM budget, crash reservations, verified evidence, pause/resume and explicit sealing before independent comparison. It reuses the existing numerical worker and FEM evaluator. Scripted-editor tests verify the interface and accounting; they are not evidence of live unrestricted Codex discovery. A live authenticated agent run, repeated independent generalization and trustworthy long-horizon memory remain research milestones.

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
| `python -m automodsim.campaign` | Experimental resumable trusted-local coding-agent campaign |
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

