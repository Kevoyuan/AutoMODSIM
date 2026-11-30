# Autonomous Research Engine v1.1 — first experimental milestone

## Engineering decision

Extend rather than replace the rc.2 numerical harness. The new controller uses
`engine.episode`, `engine.invoke`, `engine.normalize` and the existing full
Python `propose_design(request)` contract. The verified FEM solver, worker and
historical research files remain unchanged. The campaign is a separate module
so the rc.2 release candidate can remain frozen.

## Start, pause, resume and seal

Linux/macOS POSIX trusted-local environment; install the package, install and
authenticate Codex CLI separately. Provider charges may apply.

~~~sh
python -m pip install -r requirements.txt -e .
python -m automodsim.campaign --out runs/campaign --budget 5 --fem-budget 200 \
  --iterations 20 --session-experiments 3 --session-seconds 900 \
  --experiment-seconds 300 --agent-env HOME --agent-env CODEX_HOME \
  --agent-command automodsim-codex-editor

python -m automodsim.campaign --out runs/campaign --resume \
  --session-experiments 3 --session-seconds 900

python -m automodsim.campaign --out runs/campaign --seal
automodsim compare --research-run runs/campaign --suite heldout --mode fem \
  --budget 5 --max-proposals 25 --seeds 47 83 --out runs/campaign-heldout
~~~

First evaluate the fixed numerical baseline (or an explicit initial source).
Every subsequent experiment invokes the external editor with the incumbent
source, immutable program, all aggregate decisions and the last eight detailed
development trace sets. The editor must change the source and supply a
hypothesis; identical source hashes are discarded. Source difference does not
prove algorithmic novelty. No editor receives held-out artifacts through this
interface. The harness scores the complete fixed case/seed suite by mean
normalized best feasible compliance with equal proposal caps. This is not
equal charged FEM across algorithms; use the existing independent matched-FEM
comparison for that question.

The campaign-wide iteration and FEM caps, program and initial source are frozen
by a specification digest. The digest detects accidental changes, not malicious
rewrites of both the specification and its digest. Each launch has its
own time and experiment-count limits; there is no cumulative wall-time or
provider-token budget yet. Before starting an experiment the authoritative
`campaign.json` records a pending reservation for its worst-case full-suite
FEM charge. On a normal commit, actual traced calls replace the reservation.
On a timeout or interrupted process, the entire reservation is charged against
the budget; observed FEM calls and uncertain reserved calls are reported
separately. Interrupted experiments are discarded rather than replayed or
credited as completed. Recovering a pending experiment preserves any written
source and traces; a kill during the temporary editor may lose its unfinished
workspace. A killed controller may also leave an orphan editor/worker process;
process-group termination is not guaranteed after SIGKILL of the controller.
The lock prevents concurrent local writers. A corrupted or missing
committed source/trace/metrics file or changed evaluator/package version causes
resume to fail closed. This is not an authenticated ledger, multi-host locking
or a power-loss-proof transaction.

The campaign JSON is authoritative; history, config, accepted source and
summary are projections. Resume reconstructs them. The final explicit seal
requires at least one fully evaluated external revision (not necessarily an
improvement), retains the best source, and prevents further edits. Only sealed
campaigns produce a complete summary accepted by the existing held-out
comparison. Never reuse held-out results as development inputs.

## Acceptance and limits

- Real numerical FEM on both development cases and seeds with scripted-editor
  pause/resume and seal; injected crash verifies conservative budget accounting.
- Evidence tampering, concurrent writer, changed evaluator and frozen
  specification tests. An injected crash after metrics write but before the
  ledger commit preserves the uncommitted record and discards its score.
- CI tests do not authenticate or invoke a real external coding provider.
- The external editor/worker is trusted local code, not a security sandbox.
  Provider credentials must be forwarded only by environment variable name.
- Current memory is recent traces plus full summary history, not semantic
  retrieval or autonomous multi-problem planning. Future milestones are live
  unrestricted agent evidence, stronger process isolation, complete dependency
  locking and larger independently held-out engineering suites.
