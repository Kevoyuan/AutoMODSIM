# AutoMODSIM

AutoMODSIM runs bounded engineering design experiments on a CPU. A mutable
Python strategy proposes designs, a trusted FEM evaluator scores them, and the
controller keeps improvements with enough evidence to replay each decision.
The default demo uses a deterministic geometry sweep and requires no model
training, private datasets, API keys, or GPU.

## Run locally

Use macOS or Linux with Python 3.9–3.12 and the pinned dependencies.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python prepare.py
python research.py --out runs/demo
python research.py --score runs/demo/0001/candidate.json
python -m unittest discover -s tests -v
```

For a baseline-only run, pass `--trials 0`. To repeat a run, give it a fresh
output directory. The controller refuses to overwrite a run directory.

## Benchmark and measured results

A 32 × 12 cantilever has its left edge clamped. Separate downward and rightward
unit point loads act at the midpoint of the right edge. The solver uses two
constant-strain triangles per design cell, linear plane stress, unit thickness,
Poisson ratio 0.3, and elastic moduli of 1 (solid) and 0.001 (void). Each mask uses
exactly 192 solid cells in one edge-connected component attached to the clamp.
Both cells next to the load node must be solid.

The objective is the arithmetic mean of the two compliances, each calculated
as load dot displacement. Lower is better.

| Design | Vertical | Horizontal | Mean | Solid cells |
| --- | ---: | ---: | ---: | ---: |
| Uniform beam, trial 0 | 563.246403 | 6.330331 | 284.788367 | 192 |
| Tapered beam, trial 1 | 400.733786 | 6.644027 | 203.688906 | 192 |

The best design reduced mean compliance by 28.48%. Trials 2–5 were discarded,
including a repeat of the winner at trial 3. Two independent runs produced the
same winning mask and scores on Python 3.9.6, NumPy 1.26.3, and SciPy 1.12.0.
The five tests also check the solver against an analytical triangle, validate
constraint rejection, replay the winning mask, and verify the agent interface
using a local scripted agent. Floating-point last digits can vary across systems.
The coarse grid and ersatz void are benchmark modeling choices. A finer mesh,
stress checks, and manufacturing constraints are needed for engineering use.

## Research loop

[program.md](../program.md) defines the experiment brief.
[prepare.py](../prepare.py) defines the benchmark and structured mesh.
[design.py](../design.py) implements `propose(spec, trial, incumbent)`. The
controller starts with the baseline at trial 0 and runs five proposals by
default. Each trial gets one candidate mask. Crashes, invalid masks, timeouts,
and ties consume a trial. Generation has a configurable wall-clock timeout
per process. Acceptance requires an improvement greater than 1e-9. The seed is
part of the specification and strategies should use it explicitly.

Each numbered trial directory stores the candidate strategy source, its SHA-256,
the returned mask when available, and the decision with metrics or an error.
`run.json` records the benchmark, environment versions, budget, and protected
file fingerprints. `best.json` contains the final incumbent. Kept source is
passed to the next trial, and discarded edits survive only in the run record.
Use `--design path/to/design.py` to start another run from a saved strategy.
Trial 0 is still a fresh baseline. For exact mask replay, use `--score` with
that trial's candidate JSON.

### Optional coding agent

Supply a local wrapper as the last command-line option.

```sh
python research.py --out runs/agent --trials 5 --timeout 120 \
  --agent python /absolute/path/to/your_agent_wrapper.py
```

The wrapper runs once per post-baseline trial in a fresh temporary directory.
It reads `program.md` and `request.json`, edits `design.py`, and exits.
`request.json` contains the spec, trial number, and incumbent mask and metrics.
Package any external generator calls in the strategy or wrapper. Use an
absolute path for the wrapper and arrange any credentials needed by your
chosen agent separately. The controller does not call an LLM itself.

### Evaluator boundary

The candidate subprocess returns JSON. The parent process validates the mask
and computes compliance independently. Protected files stay outside the trial
directory and their hashes are checked after each trial. These controls catch
accidental edits. Temporary directories, Python isolated mode, process group
cleanup, and timeouts are **not a security sandbox**. Commands run with the
current user's filesystem and network permissions and inherit most environment
variables. For untrusted code, use a separate restricted container or VM with
read-only trusted code, explicit resource limits, and no secrets or host mounts.

## Plug in a geometry, generator, or FEM backend

- **Geometry** implements `mesh(spec) -> (points, triangles, cells)`, where
  `cells` maps each triangle to its row-major design cell. The benchmark
  expects 2D points and the original clamp and load-node coordinates.
- **Generation** implements `propose(spec, trial, incumbent)` or calls a
  tool that can supply a mask. Every generator is scored by the same evaluator.
- **FEM** implements `fem(points, triangles, modulus, poisson, free, loads)`
  and returns one compliance per load column. Pass trusted implementations to
  `evaluate(mask, spec=..., mesh=..., fem=...)` in your own benchmark runner.
  The stock CLI fixes these backends for comparable runs. Assign a new benchmark
  version when changing geometry, loads, material, or scoring.

### Optional PhysicsNeMo workflows

These are documented extension paths. The CPU demo and tests cover only the
bundled NumPy/SciPy stack.

- **PhysicsNeMo-Mesh.** In a separate environment, use its mesh tools for
  geometry preparation, then export CPU arrays for the geometry interface.
  Carry triangle-to-design-cell IDs through the conversion, preserve coordinate
  conventions and boundary nodes, and verify compliance on the baseline
  before comparing results. A surface mesh of a 3D part would require a
  different benchmark and FEM backend.
  [NVIDIA PhysicsNeMo-Mesh guide](https://docs.nvidia.com/physicsnemo/latest/user-guide/mesh.html)
- **Pretrained structural TopoDiff.** Start with the original authors' released
  weights and sampling workflow, or use a checkpoint verified compatible with
  the corresponding PhysicsNeMo inference code. Reproduce an upstream
  inference case first. For this benchmark, encode the clamp, load, and volume
  constraints using the checkpoint's conditioning schema, record checkpoint
  identity and sampling seed, and export the density field from the external
  environment. Align the field to the 12 × 32 grid with row zero at the bottom,
  then use stable ranking to select the top 192 cells. Feed the resulting
  binary mask to the evaluator, which can reject disconnected samples. Upstream
  conditioning, example inputs, checkpoint formats, and GPU requirements
  depend on the chosen release. No checkpoint, inference adapter, or
  compatibility with this two-load setup has been verified here.
  [MIT TopoDiff project and pretrained weights](https://decode.mit.edu/projects/topodiff/)
  [PhysicsNeMo TopoDiff recipe](https://docs.nvidia.com/physicsnemo/26.11/physicsnemo/examples/generative/topodiff/README.html)
