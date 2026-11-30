# Connectivity-preserving algorithm research: frozen evaluation

Study date: 2026-11-30. This is a separate numerical study, not a result of
the earlier Point-E/Qwen flagship. No new framework module or solver change.

## Protocol and provenance

- Protected harness: `ab0d186feb92f4cade9eb57ed82e8164469c72a5`.
- Frozen validation commit: [e592940](https://github.com/Kevoyuan/AutoMODSIM/commit/e592940f50777741343005e9e0042ed6eb7176a0).
- Winner: Exp 05, `edb5a5691713e5fe493a5cbf07face9237303edc`.
- Source SHA256: `67f4f86b5405daf7ac0c50cecf0a158bd4a9e8a9f9819f4a6dd302b1b60f65d3`.
- Ten interactive/scheduled AI-authored source revisions, 4 KEEP and 6
  DISCARD, 200 candidate development FEM calls (not total study compute).
  Development: 2D and 3D cantilevers, seeds 11 and 29, five proposals each,
  face connectivity, pads, 75% volume cap. All 200 candidate proposals valid.
- [Complete hypothesis and revision log](../research_log.md) and
  [predeclared freeze manifest](../research_freeze.json).
- Validation [run 46519560176](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46519560176)
  and [CPU CI 46519560081](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46519560081)
  both succeeded on the exact frozen commit. The validation run verified the
  source hash and reproduced the development score within 1e-9 before final tests.
- [Raw evidence artifact 15427310962](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46519560176/artifacts/15427310962).
  Uploaded ZIP size 16,413,696 bytes; SHA256 reported by Actions:
  `4794fc99e48e2f8879217015186bf8f597301be0b52050ebf196f6c836b44a77`.
  These metadata and results were read from CI logs; ZIP bytes have not been
  independently downloaded or rehashed. Artifact retention/login may apply.

## Development result

The winning algorithm constructs a connected initial shape (flange/web
seed with connected-removal fallback), then performs small, connectivity-
checked exchanges using observed strain energy. Addition uses neighboring
energy divided by occupied neighbor count in 2D and its square root in 3D;
removal uses cell energy and geometric prior. No private FEM or training.

Mean normalized compliance 1.2583924018 versus 1.2999772422 for the
strongest equal-proposal baseline (hybrid), a 3.20% reduction. The baseline
used 16/20 valid proposals versus 20/20 for the winner. Hybrid did not
complete its equal-FEM development budget (18/20); no score imputed.

## Independent held-out comparison

Four 3D domains, seeds 47 and 83, five proposals or five charged FEM
calls per episode, proposal cap 25. Public case definitions, not secret tests.
Normalization: the existing beam-scale normalization in engine.normalize,
not full-solid FEM normalization. Lower is better. All 80 episodes complete.

| Method | Equal proposals | Valid proposals / 40 | Equal FEM | FEM calls |
| --- | ---: | ---: | ---: | ---: |
| Random | 3.0604606672 | 28 | 2.4598993225 | 40 |
| Numerical | 2.3437321146 | 36 | 2.3437321146 | 40 |
| Hybrid | 2.5212043702 | 33 | 2.3952646413 | 40 |
| Procedural | 2.7116011132 | 40 | 2.7116011132 | 40 |
| Frozen Exp 05 | 2.2578262957 | 40 | 2.2578262957 | 40 |

The frozen algorithm reduces the normalized suite mean by 3.67% versus
the strongest complete baseline (numerical) in both protocols. Equal-FEM
mean by case (averaged over two seeds):

| Case | Numerical | Hybrid | Frozen Exp 05 |
| --- | ---: | ---: | ---: |
| Bracket | 5.329103 | 5.467239 | 5.026371 |
| Multi-load | 1.709055 | 1.689652 | 1.698153 |
| Long cantilever | 1.097386 | 1.157398 | 1.077657 |
| Wide multi-load | 1.239384 | 1.266769 | 1.229124 |

The winner leads the numerical method in all four case means, and the
strongest per-case fixed baseline in three of four; hybrid leads on
multi-load under equal FEM. This is not a win in every individual seed.
The candidate scores are identical across the two held-out seeds for each
case; these are not eight independent stochastic successes.

## Matched total FEM comparison with existing SIMP

Three supported rectangular cases; the nonrectangular bracket is excluded
because the existing SIMP implementation does not support it. Ten charged
calls per episode: SIMP five soft and five binary; frozen policy ten binary.
SIMP deterministic, run once per case; frozen policy averaged over two
seeds. Same mesh and 75% cap. No refinement or tuning.

| Case | SIMP | Frozen Exp 05 | Relative reduction |
| --- | ---: | ---: | ---: |
| Multi-load | 1.626429 | 1.622954 | 0.21% |
| Long cantilever | 1.466614 | 1.069579 | 27.07% |
| Wide multi-load | 1.153863 | 1.229124 | -6.52% |
| Mean | 1.415636 | 1.307219 | 7.66% |

All nine episodes complete (90 calls). Frozen method wins two of three
case means, loses on wide multi-load. The frozen method also takes longer
in each recorded episode (~1.98–2.06 s vs SIMP ~0.78–1.58 s). Equal solve
counts are not equal elapsed time. The mean is a ratio of means, not a
mean of per-case percentage improvements. Five soft iterations do not
establish SIMP convergence or general algorithm superiority.

## Scientific conclusion and next experiment

This study supports modest transfer of an AI-authored connected material
exchange algorithm under a small, fixed, public benchmark. It does not
establish literature novelty, mesh convergence, industrial performance,
statistical superiority, or an authenticated autonomous Codex run. The
agent was interactive/scheduled, and revisions were explicitly bounded.
Development is sealed. Do not select or tune this winner using these
held-out results.

The next distinct study should run the existing external Codex adapter
on the protected base in a fresh checkout, with a predeclared development
budget and a new evaluation suite not used for this study. No new agent
framework is needed. This report does not claim that a live authenticated
external coding CLI experiment has been executed.

Example development-only launch on a trusted local Linux/macOS environment
with an already installed/authenticated Codex CLI (provider quota may apply):

~~~sh
git worktree add --detach ../automodsim-codex-study ab0d186feb92f4cade9eb57ed82e8164469c72a5
cd ../automodsim-codex-study
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -e .
automodsim research --agent coding --design design.py \
  --out runs/codex-study --iterations 21 --budget 5 --fem-budget 420 \
  --seconds 7200 --experiment-seconds 300 --patience 21 \
  --agent-env HOME --agent-env CODEX_HOME \
  --agent-command automodsim-codex-editor
~~~

One starting baseline plus at most twenty editor revisions; 420 candidate
FEM calls maximum, with time/feasibility stops. The command is a documented
launch recipe, not observed live evidence. The editor/worker is for trusted
local code, not a security sandbox. Inspect the trace and actual number of
external revisions; do not treat a successful exit alone as research success.
Do not reuse the disclosed held-out suite as an independent final test of
later agents. Predeclare a new suite before that study starts.
