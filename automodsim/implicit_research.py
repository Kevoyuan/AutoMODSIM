"""Budgeted autonomous search-strategy research on PhysicsNeMo implicit geometry.

The frozen evaluator owns meshing, loads, material, volume constraints and FEM.
Trusted proposal code returns only ellipse semiaxes, never physical scores.
"""
import argparse
import csv
from dataclasses import asdict, replace
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from .engine import PACKAGE, invoke, save, time_limit
from .implicit import PROBLEM, EllipticHole, dimensions, evaluate_candidate
from .engine import normalize
from .composite import Composite, COMPOSITE_METHODS, COMPOSITE_PROGRAM

CASES = {
    "cantilever_3d": PROBLEM,
    "long_cantilever_3d": replace(PROBLEM, shape=(12, 5, 4)),
}
METHODS = {
    "random": "Sample different feasible hole aspect ratios and removed-volume targets.",
    "adaptive": "Start from a stable ellipse and refine its aspect ratio near the best feasible design.",
    "constant_area": "Hold nominal removed volume near the cap and sweep ellipse aspect ratios.",
}
PROGRAM = """# Implicit 3D research program
Minimize normalized compliance under the fixed 75% volume cap. All cases,
mesh spacing, material, loads, seeds, minimum walls and volume checks are
controlled by the evaluator. Edit only design.py and hypothesis.md. Implement
propose_design(request), returning exactly an object with rx and ry in mm.
Read history.json and evidence.json. The request has step, seed, size_mm,
volume_cap, best (null or rx, ry, compliance, fraction and other physical
metrics), and trials (all earlier candidate metrics and failure reasons).
Do not run a private mesh or solver, edit evaluation, read held-out data or
fabricate results. Propose a genuinely changed search algorithm, not just
a predefined strategy name. The controller performs all physics and scoring.
Only trusted local editors are supported; this is not a security sandbox.
"""


def propose(request, method):
    """Three reproducible baseline proposal policies; no neural model."""
    length, height, _ = request["size_mm"]
    step = request["step"]
    rng = np.random.default_rng([request["seed"], step])
    # Product of normalized ellipse radii required for the fixed volume cap.
    minimum = 4 * (1 - request["volume_cap"]) / np.pi
    xmax = 1 - 1 / length
    ymax = 1 - 1 / height
    if method == "random":
        x = rng.uniform(max(0.55, minimum / ymax + 0.025), xmax - 0.025)
        y = rng.uniform(minimum / x + 0.015, ymax - 0.015)
    elif method == "adaptive":
        best = request["best"]
        if not best or step == 0:
            x, y = 0.68, 0.68
        else:
            x0, y0 = 2 * best["rx"] / length, 2 * best["ry"] / height
            delta = 0.09 / (1 + (step - 1) // 4)
            x = np.clip(x0 + (delta if step % 2 else -delta), 0.55, xmax - 0.025)
            y = np.clip(minimum / x + 0.035, 0.4, ymax - 0.015)
    elif method == "constant_area":
        x = [0.68, 0.80, 0.58, 0.75, 0.63][step % 5]
        x = min(x, xmax - 0.025)
        y = min((minimum + 0.045) / x, ymax - 0.015)
    else:
        raise ValueError("unknown implicit strategy")
    return {"rx": float(x * length / 2), "ry": float(y * height / 2)}


def source_for(method, family="ellipse"):
    if family == "composite":
        return (
            "from automodsim.composite import propose_composite\n\n"
            f"def propose_design(request):\n    return propose_composite(request, {method!r})\n"
        )
    return (
        "from automodsim.implicit_research import propose\n\n"
        f"def propose_design(request):\n    return propose(request, {method!r})\n"
    )


def protected_hashes():
    names = ("implicit_research.py", "implicit.py", "fem.py", "problems.py",
             "engine.py", "worker.py", "codex_editor.py", "composite.py")
    return {name: hashlib.sha256((PACKAGE / name).read_bytes()).hexdigest()
            for name in names}


def episode(problem, seed, budget, source, folder, deadline, h, family="ellipse"):
    folder.mkdir()
    trace, best = [], None
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "design.py").write_text(source)
        for step in range(budget):
            row = {"step": step, "mesh_calls": 0, "fem_calls": 0, "feasible": False}
            request = dict(step=step, seed=seed, size_mm=dimensions(problem).tolist(),
                           volume_cap=problem.fraction, best=best, trials=trace)
            trace.append(row)
            # Avoid including the just-created empty row in the feedback.
            request["trials"] = trace[:-1]
            started = time.monotonic()
            try:
                packet = invoke([sys.executable, "-I", str(PACKAGE / "worker.py")],
                                work, deadline, json.dumps(request).encode())
                proposal = json.loads(packet)
                if family == "composite":
                    shape = Composite.from_spec(proposal)
                    shape.validate(dimensions(problem))
                    row.update(shape.to_spec())
                else:
                    if not isinstance(proposal, dict) or set(proposal) != {"rx", "ry"}:
                        raise ValueError("proposal must contain exactly rx and ry")
                    if any(type(proposal[k]) not in (int, float) for k in ("rx", "ry")):
                        raise ValueError("rx and ry must be numeric")
                    shape = EllipticHole(float(proposal["rx"]), float(proposal["ry"]))
                    shape.validate(dimensions(problem))
                    row.update(asdict(shape))

                def charge_fem():
                    row["fem_calls"] = 1

                with time_limit(deadline):
                    row["mesh_calls"] = 1
                    metrics, fields = evaluate_candidate(
                        problem, shape, h, seed, on_fem=charge_fem,
                    )
                row.update(metrics)
                if row["feasible"] and (best is None or
                        row["compliance"] < best["compliance"] - 1e-12):
                    best = dict(row)
                    np.savez_compressed(folder / "best.npz", **fields)
                    save(folder / "best.json", best)
            except (TimeoutError, subprocess.TimeoutExpired) as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                raise
            except (ValueError, TypeError, KeyError, ArithmeticError, RuntimeError) as exc:
                row["error"] = str(exc)
            finally:
                row["runtime_seconds"] = time.monotonic() - started
                save(folder / "trace.json", trace)
    return best, trace


def run(out, *, iterations=3, budget=3, total_proposals=36, h=0.35,
        seeds=(11, 29), seconds=600, experiment_seconds=240,
        agent=None, agent_env=(), initial=None, family="ellipse"):
    if family not in ("ellipse", "composite"):
        raise ValueError("unknown geometry family")
    policies = COMPOSITE_METHODS if family == "composite" else METHODS
    program = COMPOSITE_PROGRAM if family == "composite" else PROGRAM
    if (min(iterations, budget, total_proposals, seconds, experiment_seconds) < 1
            or not np.isfinite(h) or h <= 0):
        raise ValueError("budgets and mesh spacing must be positive")
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("seeds must be distinct and nonnegative")
    # Fail explicitly before starting when the optional dependency is missing.
    physicsnemo_version = version("nvidia-physicsnemo")
    from physicsnemo.mesh.generate import mesh_implicit_domain  # noqa: F401
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    hashes = protected_hashes()
    config = dict(iterations=iterations, proposals_per_episode=budget,
                  total_proposals=total_proposals, h_mm=h, seeds=seeds,
                  seconds=seconds, experiment_seconds=experiment_seconds,
                  cases={k: asdict(p) for k, p in CASES.items()},
                  protected_sha256=hashes, physicsnemo_version=physicsnemo_version,
                  family=family, agent="external" if agent else "heuristic",
                  agent_env=list(agent_env))
    save(out / "config.json", config)
    (out / "program.md").write_text(program)
    history, accepted = [], None
    used = mesh_calls = fem_calls = 0
    start = time.monotonic()
    stop = "experiment limit"
    methods = tuple(policies)
    for i in range(iterations):
        if total_proposals - used < budget * len(CASES) * len(seeds):
            stop = "insufficient proposal budget for full suite"
            break
        if time.monotonic() >= start + seconds:
            stop = "wall-clock limit"
            break
        before = time.monotonic()
        deadline = min(start + seconds, before + experiment_seconds)
        exp = out / f"exp_{i:03d}"
        exp.mkdir()
        method = methods[i % len(methods)]
        source, hypothesis = source_for(method, family), policies[method]
        if i == 0 and initial is not None:
            method, source = "initial", Path(initial).read_text()
            hypothesis = "Evaluate the supplied starting search algorithm."
        scores, cases, error = [], [], None
        try:
            if agent and i:
                method = "external"
                source = (out / "accepted.py").read_text()
                hypothesis = "External proposal failed before declaring a hypothesis."
                with tempfile.TemporaryDirectory() as tmp:
                    work = Path(tmp)
                    (work / "design.py").write_text(source)
                    (work / "program.md").write_text(program)
                    save(work / "contract.json", {"kind": "composite" if family == "composite" else "implicit"})
                    save(work / "history.json", history)
                    evidence = []
                    for prev in history:
                        traces = {p.parent.name: json.loads(p.read_text())
                                  for p in sorted((out / prev["id"]).glob("*/trace.json"))}
                        evidence.append({"experiment": prev["id"], "traces": traces})
                    save(work / "evidence.json", evidence)
                    try:
                        invoke(agent, work, deadline, extra_env=agent_env, redact_failure=True)
                    finally:
                        if (work / "design.py").is_file():
                            source = (work / "design.py").read_text()
                        if (work / "hypothesis.md").is_file():
                            hypothesis = (work / "hypothesis.md").read_text().strip() or hypothesis
                    if not (work / "design.py").is_file() or not (work / "hypothesis.md").is_file():
                        raise ValueError("editor did not provide strategy and hypothesis")
                    if not (work / "hypothesis.md").read_text().strip():
                        raise ValueError("empty hypothesis")
            for case_id, problem in CASES.items():
                for seed in seeds:
                    best, trace = episode(problem, seed, budget, source,
                                          exp / f"{case_id}_{seed}", deadline, h, family)
                    cases.append({"case": case_id, "seed": seed,
                                  "best": best, "proposals": len(trace)})
                    if best is not None:
                        scores.append(normalize(problem, best["compliance"]))
        except (OSError, ValueError, subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            error = f"{type(exc).__name__}: {exc}"
        if protected_hashes() != hashes:
            error = "protected evaluator changed"
        traces = [r for p in exp.glob("*/trace.json") for r in json.loads(p.read_text())]
        used += len(traces)
        mesh_calls += sum(r["mesh_calls"] for r in traces)
        fem_calls += sum(r["fem_calls"] for r in traces)
        score = (float(np.mean(scores)) if error is None and
                 len(scores) == len(CASES) * len(seeds) else None)
        keep = score is not None and (accepted is None or score < accepted["score"] - 1e-9)
        record = dict(id=exp.name, parent=accepted["id"] if accepted else None,
                      strategy=method, hypothesis=hypothesis, score=score,
                      decision="keep" if keep else "discard", error=error,
                      proposals=len(traces), mesh_calls=sum(r["mesh_calls"] for r in traces),
                      fem_calls=sum(r["fem_calls"] for r in traces),
                      cumulative_proposals=used, cases=cases,
                      runtime_seconds=time.monotonic() - before,
                      source_sha256=hashlib.sha256(source.encode()).hexdigest())
        (exp / "design.py").write_text(source)
        (exp / "hypothesis.md").write_text(hypothesis + "\n")
        save(exp / "metrics.json", record)
        history.append(record)
        save(out / "history.json", history)
        cols = ("id", "parent", "strategy", "hypothesis", "score", "decision",
                "proposals", "mesh_calls", "fem_calls", "runtime_seconds", "error")
        with (out / "results.tsv").open("a") as handle:
            writer = csv.DictWriter(handle, cols, delimiter="\t", extrasaction="ignore")
            if i == 0:
                writer.writeheader()
            writer.writerow(record)
        if keep:
            accepted = record
            (out / "accepted.py").write_text(source)
        if accepted is None or error == "protected evaluator changed" or (
                error and "KeyboardInterrupt" in error):
            stop = error or "no feasible baseline"
            break
    result = dict(winner=accepted["id"] if accepted else None,
                  score=accepted["score"] if accepted else None,
                  proposals=used, mesh_calls=mesh_calls, fem_calls=fem_calls, stop=stop)
    save(out / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--family", choices=("ellipse", "composite"), default="ellipse")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--total-proposals", type=int, default=36)
    parser.add_argument("--h", type=float, default=0.35)
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 29])
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--experiment-seconds", type=int, default=240)
    parser.add_argument("--design", type=Path)
    parser.add_argument("--agent-env", action="append", default=[])
    parser.add_argument("--agent-command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.agent_env and not args.agent_command:
        parser.error("--agent-env requires --agent-command")
    if any(not name.isidentifier() for name in args.agent_env):
        parser.error("--agent-env accepts variable names only")
    try:
        result = run(args.out, iterations=args.iterations, budget=args.budget,
                     total_proposals=args.total_proposals, h=args.h, seeds=args.seeds,
                     seconds=args.seconds, experiment_seconds=args.experiment_seconds,
                     initial=args.design, agent=args.agent_command, agent_env=args.agent_env,
                     family=args.family)
    except (ValueError, OSError, ImportError, PackageNotFoundError) as exc:
        parser.exit(2, f"Implicit research unavailable: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0 if result["winner"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
