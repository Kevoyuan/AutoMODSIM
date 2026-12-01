# TopoResearch

> Formerly **AutoMODSIM**.

**Minimal CPU Framework for Autonomous Engineering Algorithm Research**

Inspired by [Karpathy's autoresearch](https://github.com/karpathy/autoresearch), TopoResearch studies whether an AI agent can autonomously discover better *algorithms for generating structural designs*, rather than merely generating one structure. Everything runs on CPU using NumPy and SciPy, with zero model training, no GPU, and no hidden test server.

[Evaluation protocol](docs/protocol.md) · [Coding-agent contract](docs/agent_interface.md) · [Limitations](docs/limitations.md) · [Autonomous Codex study](results/autonomous-study/README.md)

## Closed loop

~~~mermaid
flowchart TD
    P[program.md and development history] --> A[Coding agent edits design.py]
    A --> G[propose_design generates binary masks]
    G --> V[Protected FEM evaluator checks constraints and compliance]
    V --> K{Feasible and improved on all dev cases/seeds?}
    K -->|yes: keep| A
    K -->|no: discard| A
    K -->|freeze winner| T[Independent held-out comparison and fine-mesh check]
~~~

The controller owns constraints, FEM evaluation, budgets, and keep/discard decisions. Candidate strategies in `design.py` only return binary masks and optional JSON parameters; protected core files are fingerprinted on every revision.

## Quickstart

Use Python 3.9–3.12 (tested on 3.12) in a fresh environment:

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e '.[visualization]'
toporesearch demo --out runs/demo
toporesearch compare --research-run runs/demo --suite heldout --mode both --budget 5 --max-proposals 25 --out runs/compare
~~~

To run an external coding agent (for example Codex CLI) against the autonomous research loop:

~~~sh
toporesearch research --agent coding --iterations 20 --budget 5 --fem-budget 420 \
  --seconds 21600 --experiment-seconds 900 --patience 20 \
  --agent-env HOME --agent-env CODEX_HOME \
  --agent-command toporesearch codex-editor --out runs/codex
~~~

## CLI commands

| Command | Role |
| --- | --- |
| `toporesearch research` | Run the outer keep/discard algorithm research loop |
| `toporesearch demo` | Run a short deterministic heuristic research loop + static report |
| `toporesearch compare` | Evaluate frozen accepted strategies on development or held-out suites |
| `toporesearch validate` | Re-evaluate a frozen winner on the held-out `bracket_3d` and `multi_load` cases |
| `toporesearch generate` | Run a single strategy episode (`random`, `numerical`, `hybrid`, `procedural`) |
| `toporesearch simp` | Run the CPU filtered SIMP baseline and mesh-refinement check |
| `toporesearch replay` | Independently replay a saved `.npz` binary mask in FEM |
| `toporesearch report` | Render static figures from an existing research run |
| `toporesearch codex-editor` | Built-in Codex CLI workspace-write editor adapter |

## Autonomous coding-agent study

A 20-round unattended Codex study started from the `random` heuristic under the [study protocol](results/autonomous-study/protocol.md):

- **Development loop**: Codex completed all 20 revisions; 7 edits were retained and the development score fell by 6.89%.
- **Fine-mesh transfer**: On the 3D fine-mesh benchmark, the frozen policy's advantage over SIMP narrowed from 37.16% at 10 allowed solves to 0.09% at 100, and the original `random` heuristic achieved lower fine-mesh compliance at all four budgets. See [results/autonomous-study/README.md](results/autonomous-study/README.md).
- **Phase 3 replication**: Three independent Codex trajectories achieved 8.10%–10.38% development gains, yet on blind half-spacing fine-mesh evaluation all three trailed the initial heuristic on Case A (+0.52% to +0.80%) and varied on Case B (-5.97% to +1.67%). See [results/phase3-replication/README.md](results/phase3-replication/README.md).
- **Phase 4 fine-mesh evaluator (`--refinement 2`) & converged SIMP**: Switching development evaluation to 0.5 mm fixed the coarse-grid ranking inversion and eliminated the Case A degradation for two of three runs (`-0.00%`, `-0.04%`, `+0.26%` vs `initial`), with all three improving Case B (`-0.40%` to `-5.75%`); however, converged SIMP (`simp-100`) still reached `-11.60%` on Case B (`+11.83%` on Case A). See [results/phase4-fine-mesh/README.md](results/phase4-fine-mesh/README.md).
- **Phase 5 multi-load `DEV`, matched-budget control & 5-seed CIs**: Adding `multi_load_dev` `(8, 5, 4)` to `DEV` beat the 480-solve continuous `random` control (`1.798267`) across all three trajectories (`1.595771`–`1.718329` in 234–264 solves). Over 5 blind seeds (`47, 53, 67, 71, 83`), `phase5-run2` (`-10.53%`) and `phase5-run3` (`-11.06%`) matched 100-solve converged SIMP (`-11.08%`) on dual-load Case B using 25 solves, while trading off uniaxial Case A (`+11.53%`, `+33.29%`) via a load-agnostic hollow box-beam prior. See [results/phase5-multiload-dev/README.md](results/phase5-multiload-dev/README.md).

## Scope and archive

TopoResearch is research software for small linear-elastic voxel domains (`cantilever_2d`, `cantilever_3d`, `bracket_3d`, `multi_load`, etc.) and does not certify engineering safety or manufacturability. See [docs/limitations.md](docs/limitations.md).

Earlier multi-backend explorations (OAT, Point-E, PhysicsNeMo implicit geometry, OAT3D preflight, local Qwen formula discovery, and 22 CI workflows) are preserved on git tag `archive/v1-multibackend` so `main` stays focused on the core CPU research loop. Original code is [MIT-licensed](LICENSE).
