"""Budget-controlled, independent comparison of frozen design strategies."""

from dataclasses import asdict, replace
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import scipy

from .engine import HYPOTHESES, episode, fingerprints, normalize, save, strategy_source, time_limit
from .fem import evaluate
from .problems import CASES, DEV, SEEDS

FINAL_SEEDS = (47, 53, 67, 71, 83)
MANIFEST_VERSION = 1


def suite_cases(suite):
    if suite == "development":
        return {name: CASES[name] for name in DEV}
    if suite != "heldout":
        raise ValueError("unknown comparison suite")
    # Keep case semantics (e.g. multi_load selects two RHS in the FEM solver)
    # while giving each physical domain a unique reporting identifier.
    return {
        "bracket_3d": CASES["bracket_3d"],
        "multi_load": CASES["multi_load"],
        "cantilever_long_3d": replace(CASES["cantilever_3d"], shape=(14, 5, 4)),
        "multi_load_wide_3d": replace(CASES["multi_load"], shape=(10, 5, 6)),
    }


def frozen_source(run_dir):
    """Reject a changed evaluator or winner rather than silently compare it."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    winner_id = summary.get("winner")
    if not winner_id or summary.get("status") != "complete":
        raise ValueError("research run has no complete accepted strategy")
    winner = json.loads((run_dir / winner_id / "metrics.json").read_text())
    source = (run_dir / "accepted.py").read_text()
    if winner.get("decision") != "keep":
        raise ValueError("winner is not an accepted revision")
    if hashlib.sha256(source.encode()).hexdigest() != winner["source_sha256"]:
        raise ValueError("accepted strategy source changed")
    if fingerprints() != config["protected_sha256"]:
        raise ValueError("research evaluator changed; rerun research at this revision")
    return source


def comparison_row(problem, case_id, seed, mode, strategy, source, target,
                   proposal_cap, folder, seconds, *, refinement=1, audit_refinement=None, sandbox=None):
    proposals = target if mode == "proposals" else proposal_cap
    fem_limit = target if mode == "fem" else None
    start = time.monotonic()
    error = None
    try:
        ep_kwargs = dict(fem_limit=fem_limit, refinement=refinement)
        if sandbox is not None:
            ep_kwargs["sandbox"] = sandbox
        _, trace = episode(
            problem, seed, proposals, source, folder, start + seconds, **ep_kwargs,
        )
    except (TimeoutError, subprocess.TimeoutExpired) as exc:
        error = type(exc).__name__ + ": " + str(exc)
        trace_path = folder / "trace.json"
        trace = json.loads(trace_path.read_text()) if trace_path.exists() else []
    calls = sum(r["fem_calls"] for r in trace)
    feasible = [r for r in trace if r["feasible"]]
    best = None
    if feasible:
        # Use the selected winner, including the solver's improvement tolerance.
        best_path = folder / "best.json"
        best = json.loads(best_path.read_text()) if best_path.is_file() else min(
            feasible, key=lambda row: row["compliance"],
        )
    reached = (len(trace) == target if mode == "proposals" else calls == target)
    complete = reached and error is None
    # Incomplete episodes are not credited in a fixed-budget suite score.
    row = dict(
        case=case_id, seed=seed, mode=mode, strategy=strategy,
        target=target, proposal_cap=proposals, proposals=len(trace),
        fem_calls=calls, feasible_candidates=len(feasible),
        budget_reached=reached, complete=complete, error=error,
        compliance=best["compliance"] if best else None,
        normalized_compliance=normalize(problem, best["compliance"]) if best else None,
        mass_kg=best["mass_kg"] if best else None,
        max_displacement_mm=best["max_displacement_mm"] if best else None,
        stress_p95_mpa=best["stress_p95_mpa"] if best else None,
        runtime_seconds=time.monotonic() - start,
    )
    if audit_refinement is not None:
        row.update(audit_winner(problem, folder, best, audit_refinement, seconds))
    return row


def audit_winner(problem, folder, best, refinement, seconds):
    """Re-solve the selected binary mask once, outside the search budget."""
    audit = dict(
        audit_status="no_candidate", audit_refinement=refinement, audit_fem_calls=0,
        audit_compliance=None, audit_normalized_compliance=None,
        audit_runtime_seconds=0.0, audit_error=None, winner_mask_sha256=None,
    )
    if best is None:
        return audit
    start = time.monotonic()
    try:
        with time_limit(start + seconds):
            with np.load(folder / "best.npz", allow_pickle=False) as archive:
                mask = archive["mask"]
            audit["winner_mask_sha256"] = hashlib.sha256(mask.tobytes()).hexdigest()
            audit["audit_fem_calls"] = 1
            metrics, _ = evaluate(problem, mask, refinement=refinement)
            if not metrics["feasible"] or not np.isfinite(metrics["compliance"]):
                raise ArithmeticError("audited winner is infeasible or has non-finite compliance")
    except TimeoutError as exc:
        audit.update(audit_status="timeout", audit_error=str(exc))
    except (OSError, KeyError, ValueError, ArithmeticError, RuntimeError) as exc:
        audit.update(audit_status="failed", audit_error=str(exc))
    else:
        audit.update(
            audit_status="complete", audit_compliance=metrics["compliance"],
            audit_normalized_compliance=normalize(problem, metrics["compliance"]),
        )
    audit["audit_runtime_seconds"] = time.monotonic() - start
    return audit


def summarize(rows, modes, strategies, *, audit=False):
    score_key = "audit_normalized_compliance" if audit else "normalized_compliance"
    result = []
    for mode in modes:
        for strategy in strategies:
            group = [r for r in rows if r["mode"] == mode and r["strategy"] == strategy]
            valid = [r for r in group if r["complete"] and r[score_key] is not None]
            summary = dict(
                mode=mode, strategy=strategy, episodes=len(group),
                completed=sum(r["complete"] for r in group),
                feasible_episodes=len(valid),
                proposals=sum(r["proposals"] for r in group),
                fem_calls=sum(r["fem_calls"] for r in group),
                feasible_candidates=sum(r["feasible_candidates"] for r in group),
                score=(sum(r[score_key] for r in valid) / len(group)
                       if group and len(valid) == len(group) else None),
            )
            if audit:
                summary.update(
                    audited_episodes=sum(r["audit_status"] == "complete" for r in group),
                    audit_fem_calls=sum(r["audit_fem_calls"] for r in group),
                )
            result.append(summary)
    return result


def suite_status(rows):
    if rows and all(r.get("score") is not None and r["completed"] == r["episodes"] for r in rows):
        return "complete"
    if any(r.get("score") is not None or r.get("feasible_episodes", 0) > 0 for r in rows):
        return "partial"
    if any("audited_episodes" in r and r["feasible_candidates"] > 0 for r in rows):
        return "partial"
    return "failed"


def manifest_digest(config):
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def comparison_plan(suite, mode, budget, proposal_cap, seeds, seconds, refinement,
                    audit_refinement, sources, *, sandbox=None):
    if (type(budget) is not int or type(proposal_cap) is not int or not 1 <= budget <= proposal_cap
            or type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 1):
        raise ValueError("positive budgets required; proposal cap must be >= budget")
    for level in (refinement,) if audit_refinement is None else (refinement, audit_refinement):
        if type(level) is not int or level not in (1, 2, 3):
            raise ValueError("search and audit refinement must be 1, 2, or 3")
    cases = suite_cases(suite)
    if mode not in ("proposals", "fem", "both"):
        raise ValueError("unknown budget mode")
    modes = ("proposals", "fem") if mode == "both" else (mode,)
    seeds = tuple(seeds if seeds is not None else (SEEDS if suite == "development" else FINAL_SEEDS))
    if not seeds or any(type(seed) is not int or seed < 0 for seed in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct nonnegative integers")
    if suite == "heldout" and set(seeds) & set(SEEDS):
        raise ValueError("held-out seeds overlap development")
    config = dict(
        schema_version=MANIFEST_VERSION, suite=suite, modes=modes, budget=budget, proposal_cap=proposal_cap,
        seconds_per_episode=seconds, seeds=seeds, refinement=refinement,
        audit_refinement=audit_refinement,
        cases={key: asdict(value) for key, value in cases.items()},
        protected_sha256=fingerprints(),
        strategy_sha256={k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()},
        runtime=dict(
            python=platform.python_version(), implementation=platform.python_implementation(),
            system=platform.system(), machine=platform.machine(),
            numpy=np.__version__, scipy=scipy.__version__,
        ),
    )
    if sandbox is not None and sandbox.mode != "process":
        config["sandbox_policy"] = asdict(sandbox)
    return cases, dict(config, manifest_sha256=manifest_digest(config))


def compare(out, *, suite="heldout", mode="both", budget=5, proposal_cap=25,
            seeds=None, seconds=120, research_run=None, refinement=1,
            audit_refinement=None, strategy_file=None, freeze_only=False, sandbox=None):
    """Run a comparison or freeze its inputs without running any simulations."""
    if research_run is not None and strategy_file is not None:
        raise ValueError("choose either a research run or an explicit strategy file")
    sources = {method: strategy_source(method) for method in HYPOTHESES}
    if research_run is not None:
        sources["accepted"] = frozen_source(research_run)
    if strategy_file is not None:
        sources["accepted"] = Path(strategy_file).read_bytes().decode("utf-8")
    cases, config = comparison_plan(
        suite, mode, budget, proposal_cap, seeds, seconds, refinement, audit_refinement, sources,
        sandbox=sandbox,
    )
    return run_comparison(Path(out), config, cases, sources, freeze_only=freeze_only, sandbox=sandbox)


def replay_comparison(out, manifest, *, sandbox=None):
    """Check all frozen inputs before running in a new directory."""
    manifest = Path(manifest)
    config = json.loads(manifest.read_text())
    if not isinstance(config, dict) or config.get("schema_version") != MANIFEST_VERSION:
        raise ValueError("unsupported comparison manifest schema")
    digest = config.pop("manifest_sha256", None)
    if digest != manifest_digest(config):
        raise ValueError("comparison manifest checksum mismatch")
    saved_policy = config.get("sandbox_policy")
    effective_sandbox = sandbox
    if saved_policy is not None:
        from .sandbox import SandboxPolicy

        frozen_policy = SandboxPolicy(**saved_policy)
        if sandbox is None:
            effective_sandbox = frozen_policy
        elif sandbox.mode != frozen_policy.mode:
            raise ValueError(
                f"cannot override frozen sandbox mode {frozen_policy.mode!r} with {sandbox.mode!r}"
            )
    names = config["strategy_sha256"]
    allowed = set(HYPOTHESES)
    if not isinstance(names, dict) or set(names) not in (allowed, allowed | {"accepted"}):
        raise ValueError("invalid strategy names in comparison manifest")
    source_dir = manifest.parent / "sources"
    sources = {
        name: (source_dir / f"{name}.py").read_bytes().decode("utf-8")
        for name in (*HYPOTHESES, "accepted") if name in names
    }
    modes = config["modes"]
    if modes not in (["proposals"], ["fem"], ["proposals", "fem"]):
        raise ValueError("invalid budget modes in comparison manifest")
    cases, current = comparison_plan(
        config["suite"], "both" if len(modes) == 2 else modes[0],
        config["budget"], config["proposal_cap"], config["seeds"],
        config["seconds_per_episode"], config["refinement"], config["audit_refinement"], sources,
        sandbox=effective_sandbox,
    )
    if current["strategy_sha256"] != names:
        raise ValueError("frozen strategy source changed")
    if current["manifest_sha256"] != digest:
        raise ValueError("frozen cases, evaluator, or runtime differ from the current environment")
    return run_comparison(Path(out), current, cases, sources, sandbox=effective_sandbox)


def run_comparison(out, config, cases, sources, *, freeze_only=False, sandbox=None):
    if not freeze_only and sandbox is not None and sandbox.mode == "docker":
        from .sandbox import check_docker_available

        ok, reason = check_docker_available()
        if not ok:
            raise RuntimeError(f"Docker sandbox unavailable (fail-closed): {reason}")
    out.mkdir(parents=True, exist_ok=False)
    src_dir = out / "sources"
    src_dir.mkdir()
    for name, source in sources.items():
        (src_dir / f"{name}.py").write_bytes(source.encode("utf-8"))
    save(out / "config.json", config)
    status_path = out / "status.json"
    digest = config["manifest_sha256"]
    save(status_path, dict(status="frozen" if freeze_only else "running", manifest_sha256=digest))
    if freeze_only:
        return config
    try:
        result = run_episodes(out, config, cases, sources, sandbox=sandbox)
    except KeyboardInterrupt:
        save(status_path, dict(status="interrupted", manifest_sha256=digest))
        raise
    except Exception as exc:
        save(status_path, dict(status="failed", manifest_sha256=digest, error=str(exc)))
        raise
    save(status_path, dict(status=suite_status(result), manifest_sha256=digest))
    return result


def run_episodes(out, config, cases, sources, *, sandbox=None):
    rows = []
    audit_refinement = config["audit_refinement"]
    protected = config["protected_sha256"]
    for budget_mode in config["modes"]:
        for name, source in sources.items():
            parent = out / budget_mode / name
            parent.mkdir(parents=True)
            for case_id, problem in cases.items():
                for seed in config["seeds"]:
                    row_kwargs = dict(refinement=config["refinement"], audit_refinement=audit_refinement)
                    if sandbox is not None:
                        row_kwargs["sandbox"] = sandbox
                    row = comparison_row(
                        problem, case_id, seed, budget_mode, name, source, config["budget"],
                        config["proposal_cap"], parent / f"{case_id}_{seed}", config["seconds_per_episode"],
                        **row_kwargs,
                    )
                    if fingerprints() != protected:
                        raise ValueError("protected evaluator changed during comparison")
                    rows.append(row)
                    save(out / "episodes.json", rows)
                    with (out / "episodes.tsv").open("a") as handle:
                        writer = csv.DictWriter(handle, row.keys(), delimiter="\t")
                        if len(rows) == 1:
                            writer.writeheader()
                        writer.writerow(row)
    result = summarize(rows, config["modes"], sources, audit=audit_refinement is not None)
    save(out / "summary.json", result)
    with (out / "summary.tsv").open("w") as handle:
        writer = csv.DictWriter(handle, result[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(result)
    return result
