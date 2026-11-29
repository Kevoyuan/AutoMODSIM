# Terminal coding-agent contract

Use an executable wrapper for a trusted local editor. The command is passed as an argument vector. An example invocation is:

```sh
automodsim research --agent coding --budget 5 --iterations 3 --fem-budget 60 \
  --out runs/editor --agent-command /absolute/path/to/editor-wrapper
```

After the baseline, the wrapper receives a temporary working directory with the accepted design.py, human program.md and development history.json. Write the scientific rationale to hypothesis.md and edit design.py. The worker calls propose_design(request). Return a dictionary containing a binary mask and optional JSON-compatible params. Read domain, pads, target, step, seed, problem and best from the request. For best, a null value means there is no feasible observation yet. Otherwise score, mask, energy and params reproduce the current best. Routing stdout to a debugging stream in design.py would corrupt its JSON response. The CLI handles execution and decisions.

The local scripted-editor integration test verifies modification, failure recording and rollback. The study uses the deterministic heuristic. No paid model or external LLM was run. For a live provider, the wrapper must capture its own usage and billing records.

Only PATH, SYSTEMROOT, TMPDIR and LANG are copied into child environments, plus numeric-library settings. Temporary directories, deadlines, source fingerprints and process-group cleanup protect normal experiments from accidental interference. Code still has the operating-system user's filesystem and network permissions. Experiments assume trusted code. Untrusted editors need an externally isolated runner with read-only inputs, restricted networking, no credentials and memory/disk limits. An in-process FEM call made privately by a malicious strategy cannot be accounted for by this protocol.
