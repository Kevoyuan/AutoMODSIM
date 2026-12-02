# CLI Reference, LLM Adapters & Container Sandbox

This document collects the full command reference, external LLM editor recipes, and optional Docker container isolation commands moved out of the root [README.md](../README.md). For the coding-agent workspace contract, see [agent_interface.md](agent_interface.md).

## Installation

Use Python 3.9–3.12 (verified on Python 3.12.13) in a fresh virtual environment:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e '.[dev,visualization]'
```

Optional extras in `pyproject.toml`:
- `.[visualization]` — installs `matplotlib>=3.8` for static reports and figure generation.
- `.[cross-solver]` — installs `scikit-fem>=10` for independent P1/Q1 FEM verification.
- `.[dev]` — installs `pytest>=8` and `scikit-fem>=10`.

---

## CLI Command Reference

| Command | Role |
| --- | --- |
| `toporesearch research` | Run the outer keep/discard algorithm discovery loop |
| `toporesearch demo` | Run a short deterministic heuristic research loop + static report |
| `toporesearch compare` | Evaluate frozen accepted strategies on development or held-out suites |
| `toporesearch validate` | Re-evaluate a frozen winner on held-out `bracket_3d` and `multi_load` cases |
| `toporesearch generate` | Run a single strategy episode (`random`, `numerical`, `hybrid`, `procedural`) |
| `toporesearch simp` | Run the CPU filtered SIMP baseline and mesh-refinement check |
| `toporesearch replay` | Independently replay a saved `.npz` binary mask in FEM |
| `toporesearch report` | Render static figures from an existing research run |
| `toporesearch api-editor` | Minimal OpenAI-compatible LLM API / Ollama editor adapter |
| `toporesearch codex-editor` | Built-in Codex CLI workspace-write editor adapter |
| `toporesearch exchange-editor` | Model-agnostic file-exchange editor adapter |

---

## Running External LLM Coding Agents

### 1. Any OpenAI-Compatible API (OpenAI, DeepSeek, OpenRouter, etc.)

```sh
export LLM_API_KEY="sk-..."
toporesearch research --agent coding --iterations 10 --budget 5 --fem-budget 240 \
  --refinement 2 --out runs/api --agent-env LLM_API_KEY \
  --agent-command toporesearch api-editor \
  --base-url https://api.openai.com/v1 --model gpt-4.1-mini
```

### 2. Local GPU LLM via Ollama / vLLM (No API Key Required)

```sh
toporesearch research --agent coding --iterations 10 --budget 5 --fem-budget 240 \
  --refinement 2 --out runs/ollama \
  --agent-command toporesearch api-editor \
  --base-url http://localhost:11434/v1 --model qwen2.5-coder:14b
```

### 3. OpenAI Codex CLI

```sh
toporesearch research --agent coding --iterations 20 --budget 5 --fem-budget 420 \
  --seconds 21600 --experiment-seconds 900 --patience 20 --out runs/codex \
  --agent-env HOME --agent-env CODEX_HOME \
  --agent-command toporesearch codex-editor
```

### 4. Model-Agnostic File Exchange (`exchange-editor`)

Use `toporesearch exchange-editor` when delegating edits to any external agent, subagent, or human-in-the-loop workflow without binding to a specific provider SDK. See [results/phase6-load-aware/protocol.md](../results/phase6-load-aware/protocol.md) for the exact Phase 6 protocol.

---

## Optional Docker Container Sandbox

By default, proposal workers run under `--sandbox process` (`python -I worker.py`), which protects against accidental interference in trusted-local setups but is not a hard security boundary.

To isolate untrusted `design.py` proposals in a network-disabled, read-only, non-root (`65534:65534`), capability-dropped container built from [Dockerfile.sandbox](../Dockerfile.sandbox) with fail-closed behavior if Docker is unavailable:

```sh
docker build -f Dockerfile.sandbox -t toporesearch-sandbox:latest .

toporesearch research --sandbox docker --sandbox-image toporesearch-sandbox:latest \
  --agent coding --iterations 10 --budget 5 --fem-budget 240 \
  --refinement 2 --out runs/docker-study \
  --agent-command toporesearch api-editor --base-url https://api.openai.com/v1 --model gpt-4.1-mini
```

The same `--sandbox docker --sandbox-image toporesearch-sandbox:latest` flags are supported by `toporesearch compare` and preserved inside frozen comparison manifests for replay.

---

## Reproducing Published Studies & Figures

All published studies use single-threaded BLAS for deterministic CPU benchmarking and append-only run directories:

```sh
# Run unit and regression test suite (82 tests)
pytest -q

# Reproduce Phase 8 strong non-LLM controls, cross-solver audit & profiling
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python results/phase8-controls/run_study.py --publish

# Reproduce Phase 9 component ablation, BESO sensitivity & BC generalization
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python results/phase9-ablation/run_ablation.py --publish

# Reproduce Phase 9 matched-budget outer-loop controls
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python results/phase9-outer-loop/run_outer_study.py --publish

# Regenerate README and technical report figures from archived JSON data
python scripts/generate_readme_figures.py
```
