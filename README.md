# TopoResearch

**Minimal CPU Framework for Autonomous Topology Optimization Algorithm Research**

Inspired by [Karpathy's autoresearch](https://github.com/karpathy/autoresearch), TopoResearch studies whether an AI agent can autonomously discover better *algorithms for generating structural designs*, rather than merely generating one structure. Everything runs on CPU using NumPy and SciPy, with zero model training, no GPU, and no hidden test server.

[Evaluation protocol](docs/protocol.md) · [Coding-agent contract](docs/agent_interface.md) · [Limitations](docs/limitations.md) · [Autonomous Codex study](results/autonomous-study/README.md)

## How it works

![TopoResearch autonomous ratchet progress and 3D von Mises stress evolution](docs/teaser.png)

Following `autoresearch`, the entire loop separates into four responsibilities:

- **`toporesearch/problems.py` & `fem.py` (Protected, read-only)** — defines 2D/3D domains (`cantilever_2d`, `cantilever_3d`, `multi_load_dev`), `load_axes`, face-connectivity/volume checks, and 0.5 mm P1 simplex FEM (`--refinement 2`). SHA-256 fingerprinted on every revision.
- **`design.py` (Mutable)** — the *only* code the agent edits (`propose_design(request)` returning a binary mask from `domain`, `pads`, `target`, `load_axes`, and `best["energy"]`).
- **`toporesearch/assets/program.md` (Brief)** — the human-authored objective, constraints, and protocol rules.
- **`toporesearch/engine.py` (Ratchet controller)** — runs 5 proposals per `(case, seed)`, keeps a revision only if 100% feasible and strictly lower score (`Δ < -1e-9`), otherwise rolls back, and archives `history.json`, `results.tsv`, and `accepted.py`.

## Quickstart

Use Python 3.9–3.12 (tested on 3.12) in a fresh environment:

~~~sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e '.[visualization]'
toporesearch demo --out runs/demo
toporesearch compare --research-run runs/demo --suite heldout --mode both --budget 5 --max-proposals 25 --out runs/compare
~~~

To run an external LLM via any OpenAI-compatible API (OpenAI, DeepSeek, OpenRouter, etc.):

~~~sh
export LLM_API_KEY="sk-..."
toporesearch research --agent coding --iterations 10 --budget 5 --fem-budget 240 \
  --refinement 2 --out runs/api --agent-env LLM_API_KEY \
  --agent-command toporesearch api-editor --base-url https://api.openai.com/v1 --model gpt-4.1-mini
~~~

Or with a local GPU LLM via Ollama / vLLM (no API key required):

~~~sh
toporesearch research --agent coding --iterations 10 --budget 5 --fem-budget 240 \
  --refinement 2 --out runs/ollama \
  --agent-command toporesearch api-editor --base-url http://localhost:11434/v1 --model qwen2.5-coder:14b
~~~

Or with Codex CLI:

~~~sh
toporesearch research --agent coding --iterations 20 --budget 5 --fem-budget 420 \
  --seconds 21600 --experiment-seconds 900 --patience 20 --out runs/codex \
  --agent-env HOME --agent-env CODEX_HOME \
  --agent-command toporesearch codex-editor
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
| `toporesearch api-editor` | Minimal OpenAI-compatible LLM API / Ollama editor adapter |
| `toporesearch codex-editor` | Built-in Codex CLI workspace-write editor adapter |
| `toporesearch exchange-editor` | Model-agnostic file-exchange editor adapter |

## Autonomous coding-agent study

A 20-round unattended Codex study started from the `random` heuristic under the [study protocol](results/autonomous-study/protocol.md):

- **Development loop**: Codex completed all 20 revisions; 7 edits were retained and the development score fell by 6.89%.
- **Fine-mesh transfer**: On the 3D fine-mesh benchmark, the frozen policy's advantage over SIMP narrowed from 37.16% at 10 allowed solves to 0.09% at 100, and the original `random` heuristic achieved lower fine-mesh compliance at all four budgets. See [results/autonomous-study/README.md](results/autonomous-study/README.md).
- **Phase 3 replication**: Three independent Codex trajectories achieved 8.10%–10.38% development gains, yet on blind half-spacing fine-mesh evaluation all three trailed the initial heuristic on Case A (+0.52% to +0.80%) and varied on Case B (-5.97% to +1.67%). See [results/phase3-replication/README.md](results/phase3-replication/README.md).
- **Phase 4 fine-mesh evaluator (`--refinement 2`) & converged SIMP**: Switching development evaluation to 0.5 mm fixed the coarse-grid ranking inversion and eliminated the Case A degradation for two of three runs (`-0.00%`, `-0.04%`, `+0.26%` vs `initial`), with all three improving Case B (`-0.40%` to `-5.75%`); however, converged SIMP (`simp-100`) still reached `-11.60%` on Case B (`+11.83%` on Case A). See [results/phase4-fine-mesh/README.md](results/phase4-fine-mesh/README.md).
- **Phase 5 multi-load `DEV`, matched-budget control & 5-seed CIs**: Adding `multi_load_dev` `(8, 5, 4)` to `DEV` beat the 480-solve continuous `random` control (`1.798267`) across all three trajectories (`1.595771`–`1.718329` in 234–264 solves). Over 5 blind seeds (`47, 53, 67, 71, 83`), `phase5-run2` (`-10.53%`) and `phase5-run3` (`-11.06%`) matched 100-solve converged SIMP (`-11.08%`) on dual-load Case B using 25 solves, while trading off uniaxial Case A (`+11.53%`, `+33.29%`) via a load-agnostic hollow box-beam prior. See [results/phase5-multiload-dev/README.md](results/phase5-multiload-dev/README.md).
- **Phase 6 load-axis conditioning (`load_axes`) & model-agnostic exchange**: Exposing `load_axes` in `request["problem"]` and running three independent 5-revision trajectories via `exchange-editor` (174 solves each) resolved the Case A / Case B trade-off: `phase6-run2` improved both cases (`-0.01%` on Case A, `-10.66%` on Case B), and `phase6-run1` beat 100-solve converged SIMP (`simp-100`) on **both** Case B (`-11.24%` vs `-11.08%`) and Case A (`+2.09%` vs `+11.83%`) with 25 solves. See [results/phase6-load-aware/README.md](results/phase6-load-aware/README.md).
- **Phase 7 frozen-strategy transfer**: At a common budget of 24 FEM calls, Phase 6 Run 1 cleared the preregistered 3-percentage-point compliance margin at both audit mesh spacings in three of four configurations. It cleared the margin against SIMP on the single-axis rectangle and against Hybrid on both L-bracket configurations. The dual-axis rectangle stayed within the margin against SIMP. See the [Phase 7 report](results/phase7-transfer/README.md) and [technical report (Chinese)](docs/technical_report.md).
- **Phase 8 strong non-LLM controls, independent `scikit-fem` verification & profiling**: Comparing frozen `phase6-run1` against sensitivity-filtered Reference BESO (`reference_beso`, Huang & Xie 2007/2010), derivative-free parameter search (`parametric_search`), and masked-domain SIMP (`general_simp`) across rectangles, L-brackets, and an out-of-family holed cantilever (`holed_cantilever_z`), independent `scikit-fem 12.0.2` P1 verification matched `toporesearch/fem.py` to `1.26e-12` relative error. Under both P1 and independent Q1 hexahedra at 24 FEM calls, `phase6-run1` led on 4 of 5 cases (while `general_simp` slightly led on dual-axis rectangle Q1, consistent with Phase 7's margin call). Append-only manifest-verified profiling showed 93.1%–95.2% residual difference between subprocess-isolated and in-process total runtimes (`propose_design` itself took `0.019 s` in-process across 24 calls for `phase6`), and unbounded 5.0-second in-process runs revealed `phase6` plateaus after call 5 (`rectangle_z`) and call 21 (`bracket_z`). See [results/phase8-controls/README.md](results/phase8-controls/README.md).
- **Phase 9 component ablation & boundary-condition generalization**: Dissecting `phase6` across 100 FEM calls (`max skfem P1 err = 4.45e-12`) showed a clear regime split: on rectangular cantilevers `ai_prior_only` captures ~98% of final gains on call 1, whereas on L-brackets and holed domains `phase6`'s BESO refinements and anisotropic/symmetry filtering provide substantial improvements beyond initialization; high-budget stagnation stems from `42–67` duplicate mask proposals as `staleness` saturates. Extending `fem.py`, `cross_solver.py`, and `GeneralSIMP` to `simply_supported` bridges and `mounting_bracket` dual-ear brackets maintained `<= 7.48e-13` P1 cross-solver agreement. See [results/phase9-ablation/README.md](results/phase9-ablation/README.md).
- **Phase 9 outer-loop LLM vs. non-LLM discovery controls**: Under a matched 144-FEM-call outer budget from a common `reference_beso` starting point on non-cantilever cases (default `python -I worker.py` process isolation), two Codex (`gpt-6.2-sol`, medium) trajectories achieved `+4.63%` and `+7.18%` development gains (vs. `+0.00%`–`+2.30%` for evolutionary genome mutation and `+4.76%`–`+4.79%` for random genome search). On held-out non-cantilever tests (`max skfem P1 err = 7.48e-13`), `llm_codex_run2` ranked 1st on both unseen simply-supported bridges (`0.003842`, `0.002092` P1) and avoided `phase6`'s `+23.0%` cantilever-prior overfitting penalty on `bridge_heldout_long`, while `llm_codex_run1` regressed on unseen biaxial bracket loading and random genome search proved competitive on `mount_heldout_biaxial` at `11.2×–22.7×` lower pairwise wall time (`28.4–54.0 s` vs `603.1–643.6 s`) and zero LLM tokens. See [results/phase9-outer-loop/README.md](results/phase9-outer-loop/README.md).

## Optional Container Sandbox

Proposal workers default to `--sandbox process` (`python -I worker.py`). To isolate untrusted `design.py` proposals in a network-disabled, read-only, non-root Docker container (built from [Dockerfile.sandbox](Dockerfile.sandbox)) with fail-closed behavior if Docker is unavailable:

~~~sh
docker build -f Dockerfile.sandbox -t toporesearch-sandbox:latest .
toporesearch research --sandbox docker --sandbox-image toporesearch-sandbox:latest ...
~~~

## Scope and archive

TopoResearch is research software for small linear-elastic voxel domains (`cantilever_2d`, `cantilever_3d`, `bracket_3d`, `multi_load`, etc.) and does not certify engineering safety or manufacturability. See [docs/limitations.md](docs/limitations.md).

Earlier multi-backend explorations (OAT, Point-E, PhysicsNeMo implicit geometry, OAT3D preflight, local Qwen formula discovery, and 22 CI workflows) are preserved on git tag `archive/v1-multibackend` so `main` stays focused on the core CPU research loop. Original code is [MIT-licensed](LICENSE).
