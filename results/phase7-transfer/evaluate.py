"""Replay a fixed Phase 7 case manifest using archived and classical strategies."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import numpy as np
import scipy

from toporesearch.comparison import audit_winner, comparison_row, manifest_digest
from toporesearch.engine import fingerprints, save, strategy_source, time_limit
from toporesearch.problems import CASES, Problem
from toporesearch.simp import optimize

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "results" / "phase6-load-aware" / "run1"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def evaluator_hashes():
    simp = ROOT / "toporesearch" / "simp.py"
    return {**fingerprints(), "simp.py": sha256(simp.read_bytes()),
            "phase7/evaluate.py": sha256(Path(__file__).read_bytes())}


def check_registered_evaluator(registered, current):
    if registered == current:
        return
    runner = "phase7/evaluate.py"
    revision = json.loads(Path(__file__).with_name("runner_revision.json").read_text())
    archived = Path(__file__).with_name("evaluate_frozen.py")
    if (revision == {"frozen_sha256": registered.get(runner), "maintained_sha256": current[runner]}
            and sha256(archived.read_bytes()) == revision["frozen_sha256"]
            and {**current, runner: revision["frozen_sha256"]} == registered):
        return
    raise ValueError("evaluator changed after preregistration")


def read_trace(folder):
    try:
        rows = json.loads((folder / "trace.json").read_text())
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError("trace must contain a list of records")
    except (OSError, ValueError) as exc:
        return [], str(exc)
    return rows, None


def trial(folder, case, problem, method, seed, source, settings):
    budget = settings["budget"]
    seconds = settings["seconds_per_stage"]
    if method == "simp":
        start = time.monotonic()
        try:
            with time_limit(start + seconds):
                result = optimize(problem, folder, budget // 2)
        except (ValueError, ArithmeticError, TimeoutError) as exc:
            finished, trace_error = read_trace(folder)
            row = dict(case=case, strategy=method, seed=seed, complete=False, error=str(exc),
                       fem_calls_lower_bound=2 * len(finished), audit_status="not_run",
                       runtime_seconds=time.monotonic() - start)
            if trace_error is not None:
                row["trace_error"] = trace_error
            return row
        row = dict(case=case, strategy=method, seed=seed, complete=True, error=None,
                   fem_calls=result["total_fem_calls"], compliance=result["best"]["compliance"],
                   runtime_seconds=time.monotonic() - start)
    else:
        row = comparison_row(problem, case, seed, "fem", method, source, budget,
                             settings["proposal_cap"], folder, seconds, refinement=1)
    if not row["complete"]:
        row["audit_status"] = "not_run"
        return row

    winner = row.get("compliance")
    row.update(audit_winner(problem, folder, winner, settings["audit_refinement"], seconds))
    if settings.get("check_refinement") is not None:
        check = audit_winner(problem, folder, winner, settings["check_refinement"], seconds)
        row.update({f"check_{key}": value for key, value in check.items()})

    trace, trace_error = read_trace(folder)
    if trace_error is not None:
        row["trace_error"] = trace_error
    cumulative = 0
    best = None
    checkpoints = {}
    for step in trace:
        cumulative += step.get("fem_calls", 2 if method == "simp" else 0)
        compliance = step.get("binary_compliance") if method == "simp" else (
            step.get("compliance") if step.get("feasible") else None
        )
        if compliance is not None and (best is None or compliance < best):
            best = compliance
        if cumulative and cumulative % 8 == 0:
            checkpoints[str(cumulative)] = best
    row["search_checkpoints"] = checkpoints
    return row


def derive_cases(registration):
    """Deterministically derive the final cases from a preregistration record."""
    digest = manifest_digest(registration)
    recipe = registration["case_recipe"]
    rect_options = recipe["rectangle_options"]
    bracket_options = recipe["bracket_options"]
    rect_shape = list(rect_options[int(digest[0:8], 16) % len(rect_options)])
    bracket_shape = list(bracket_options[int(digest[8:16], 16) % len(bracket_options)])
    cases = {}
    for prefix, base_name, shape in (
        ("rectangle", "cantilever_3d", rect_shape),
        ("bracket", "bracket_3d", bracket_shape),
    ):
        base = asdict(CASES[base_name])
        for axes in recipe["load_axes"]:
            suffix = "".join("xyz"[int(a)] for a in axes)
            cases[f"{prefix}_{suffix}"] = {
                **base,
                "shape": list(shape),
                "load_axes": [int(a) for a in axes],
            }
    return cases


def is_run_complete(rows, expected_tasks, fields):
    """Verify non-empty task coverage, uniqueness, budgets, and audits."""
    if not expected_tasks or len(rows) != len(expected_tasks):
        return False
    seen = {(row.get("case"), row.get("strategy"), row.get("seed")) for row in rows}
    if seen != set(expected_tasks):
        return False
    return all(
        row.get("complete")
        and row.get("fem_calls") == fields["budget"]
        and row.get("audit_status") == "complete"
        and (fields.get("check_refinement") is None or row.get("check_audit_status") == "complete")
        for row in rows
    )


def run(plan_path, out, workers):
    plan = json.loads(plan_path.read_text())
    fields = plan["settings"]
    if fields["budget"] < 2 or fields["budget"] % 2:
        raise ValueError("the common FEM budget must be positive and even")
    if not plan.get("cases"):
        raise ValueError("plan must define at least one case")
    sources = {"phase6": (ARCHIVE / "accepted.py").read_text(), "hybrid": strategy_source("hybrid")}
    development = json.loads((ARCHIVE / "exp_005" / "metrics.json").read_text())
    if development["decision"] != "keep" or development["source_sha256"] != sha256(sources["phase6"].encode()):
        raise ValueError("archived Phase 6 strategy differs from its accepted development revision")
    protected = evaluator_hashes()
    snapshot = dict(
        plan=plan, evaluator_sha256=protected,
        strategy_sha256={name: sha256(source.encode()) for name, source in sources.items()},
        runtime=dict(python=platform.python_version(), system=platform.system(), machine=platform.machine(),
                     numpy=np.__version__, scipy=scipy.__version__, workers=workers,
                     threads={key: os.getenv(key) for key in
                              ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}),
    )
    if plan.get("preregistration_sha256") is not None:
        registration = json.loads((plan_path.parent / "preregistration.json").read_text())
        if manifest_digest(registration) != plan["preregistration_sha256"]:
            raise ValueError("protocol changed after the case manifest was prepared")
        for key in ("settings", "seeds"):
            if plan[key] != registration[key]:
                raise ValueError(f"{key} differs from the preregistered protocol")
        if plan["cases"] != derive_cases(registration):
            raise ValueError("cases differ from the preregistered selection rule")
        check_registered_evaluator(registration["evaluator_sha256"], protected)
        if registration["strategy_sha256"] != snapshot["strategy_sha256"]:
            raise ValueError("strategy changed after preregistration")

    out.mkdir(parents=True, exist_ok=False)
    if plan.get("preregistration_sha256") is not None:
        save(out / "preregistration.json", registration)
    for name, source in sources.items():
        (out / f"{name}.py").write_text(source)
    save(out / "config.json", dict(snapshot, manifest_sha256=manifest_digest(snapshot)))
    save(out / "status.json", {"status": "running"})
    futures = {}
    expected_tasks = []
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for case, definition in plan["cases"].items():
            problem = Problem(**{**definition, "shape": tuple(definition["shape"])})
            rectangular = problem.domain().all()
            seed = plan["seeds"][0]
            tasks = [("phase6", seed), *([("simp", seed)] if rectangular else []),
                     *(("hybrid", s) for s in plan["seeds"])]
            for method, seed in tasks:
                expected_tasks.append((case, method, seed))
                task = executor.submit(trial, out / f"{case}_{method}_{seed}", case, problem,
                                       method, seed, sources.get(method), fields)
                futures[task] = (case, method, seed)
        for task in as_completed(futures):
            case, method, seed = futures[task]
            try:
                row = task.result()
            except Exception as exc:
                row = dict(case=case, strategy=method, seed=seed, complete=False,
                           audit_status="not_run", error=f"{type(exc).__name__}: {exc}")
            print(case, method, seed, row["complete"], row["audit_status"], flush=True)
            rows.append(row)
            save(out / "episodes.json", sorted(rows, key=lambda row: (row["case"], row["strategy"], row["seed"])))
    if evaluator_hashes() != protected:
        save(out / "status.json", {"status": "invalidated", "reason": "evaluator changed during run"})
        return 1
    complete = is_run_complete(rows, expected_tasks, fields)
    save(out / "status.json", {"status": "complete" if complete else "partial"})
    return int(not complete)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    raise SystemExit(run(args.plan, args.out, args.workers))
