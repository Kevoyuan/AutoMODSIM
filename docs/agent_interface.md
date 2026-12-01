# Terminal coding-agent contract

Use an executable wrapper for a trusted local editor. The command is passed as an argument vector. An example invocation is:

```sh
toporesearch research --agent coding --budget 5 --iterations 3 --fem-budget 60 \
  --out runs/editor --agent-command /absolute/path/to/editor-wrapper
```

After the baseline, the wrapper receives a temporary working directory with the accepted design.py, human program.md and development history.json. Write the scientific rationale to hypothesis.md and edit design.py. The worker calls propose_design(request). Return a dictionary containing a binary mask and optional JSON-compatible params. Read domain, pads, target, step, seed, problem and best from the request. For best, a null value means there is no feasible observation yet. Otherwise score, mask, energy and params reproduce the current best. Routing stdout to a debugging stream in design.py would corrupt its JSON response. The CLI handles execution and decisions.

The local scripted-editor integration test verifies modification, failure recording and rollback. The study uses the deterministic heuristic. No paid model or external LLM was run. For a live provider, the wrapper must capture its own usage and billing records.

Only PATH, SYSTEMROOT, TMPDIR and LANG are copied into child environments, plus numeric-library settings. Temporary directories, deadlines, source fingerprints and process-group cleanup protect normal experiments from accidental interference. Code still has the operating-system user's filesystem and network permissions. Experiments assume trusted code. Untrusted editors need an externally isolated runner with read-only inputs, restricted networking, no credentials and memory/disk limits. An in-process FEM call made privately by a malicious strategy cannot be accounted for by this protocol.

## Built-in OpenAI-compatible API editor

`toporesearch api-editor` uses only the Python standard library (`urllib.request`) and works with any OpenAI-compatible `/chat/completions` endpoint (OpenAI, DeepSeek, OpenRouter, or local Ollama / vLLM).

Configuration priority: CLI flags (`--base-url`, `--model`) > `LLM_BASE_URL` / `LLM_MODEL` > `OPENAI_BASE_URL` / `OPENAI_MODEL` > defaults (`https://api.openai.com/v1`, `gpt-4.1-mini`). API keys are read only from environment variables (`LLM_API_KEY`, `OPENAI_API_KEY`, or `--api-key-env NAME`) and are optional for `localhost` / `127.0.0.1` endpoints.

```sh
export LLM_API_KEY="sk-..."
toporesearch research --agent coding --iterations 10 --budget 5 --fem-budget 240 \
  --refinement 2 --agent-env LLM_API_KEY \
  --agent-command toporesearch api-editor --base-url https://api.openai.com/v1 --model gpt-4.1-mini
```

For local Ollama (no API key needed):

```sh
toporesearch research --agent coding --iterations 10 --budget 5 --fem-budget 240 \
  --refinement 2 \
  --agent-command toporesearch api-editor --base-url http://localhost:11434/v1 --model qwen2.5-coder:14b
```

## Built-in Codex CLI editor

Install and authenticate the Codex CLI separately. Check that `codex exec --help` is available. From a fresh checkout with TopoResearch installed, run:

```sh
toporesearch research --agent coding --iterations 3 --budget 5 --fem-budget 60 \
  --seconds 900 --experiment-seconds 300 \
  --agent-env HOME --agent-env CODEX_HOME \
  --agent-command toporesearch codex-editor
```

If an API-key-based Codex setup requires an environment credential, explicitly add the **name**, e.g. `--agent-env CODEX_API_KEY`, before `--agent-command`. Never place a key in command arguments, configuration, or the repository. Only the editor gets explicitly forwarded environment values; the proposal worker does not. This does not isolate files or credentials accessible to the same OS user.

The editor receives per-proposal development metrics and errors in `evidence.json` in addition to the prior source and aggregate history. It asks Codex to produce a new hypothesis and algorithm in the temporary workspace, with workspace-write sandbox mode and no approval escalation. The controller remains responsible for all physical evaluation and acceptance decisions. External editor failures are archived without copying potentially sensitive stderr into public artifacts.

This adapter has a mocked command-contract regression test; a live authenticated Codex run is a separate verification milestone. It may incur provider usage. The environment and CLI version determine whether the sandbox and authentication work. No LLM is required by the default CPU workflow.
