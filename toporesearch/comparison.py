"""Budget-controlled, independent comparison of frozen design strategies."""

from dataclasses import asdict, replace
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import time

from .engine import HYPOTHESES, episode, fingerprints, normalize, save, strategy_source
from .problems import CASES, DEV, SEEDS

FINAL_SEEDS = (47, 53, 67, 71, 83)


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
                   proposal_cap, folder, seconds, *, refinement=1):
    proposals = target if mode == "proposals" else proposal_cap
    fem_limit = target if mode == "fem" else None
    start = time.monotonic()
    error = None
    try:
        _, trace = episode(
            problem, seed, proposals, source, folder, start + seconds,
            fem_limit=fem_limit, refinement=refinement,
        )
    except (TimeoutError, subprocess.TimeoutExpired) as exc:
        error = type(exc).__name__ + ": " + str(exc)
        trace_path = folder / "trace.json"
        trace = json.loads(trace_path.read_text()) if trace_path.exists() else []
    calls = sum(r["fem_calls"] for r in trace)
    feasible = [r for r in trace if r["feasible"]]
    best = min(feasible, key=lambda r: r["compliance"]) if feasible else None
    reached = (len(trace) == target if mode == "proposals" else calls == target)
    complete = reached and error is None
    # Incomplete episodes are not credited in a fixed-budget suite score.
    return dict(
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


def summarize(rows, modes, strategies):
    result = []
    for mode in modes:
        for strategy in strategies:
            group = [r for r in rows if r["mode"] == mode and r["strategy"] == strategy]
            valid = [r for r in group if r["complete"] and r["normalized_compliance"] is not None]
            result.append(dict(
                mode=mode, strategy=strategy, episodes=len(group),
                completed=sum(r["complete"] for r in group),
                feasible_episodes=len(valid),
                proposals=sum(r["proposals"] for r in group),
                fem_calls=sum(r["fem_calls"] for r in group),
                feasible_candidates=sum(r["feasible_candidates"] for r in group),
                score=(sum(r["normalized_compliance"] for r in valid) / len(group)
                       if group and len(valid) == len(group) else None),
            ))
    return result


def compare(out, *, suite="heldout", mode="both", budget=5, proposal_cap=25,
            seeds=None, seconds=120, research_run=None, refinement=1):
    """Run all fixed baselines and optionally a verified frozen research winner."""
    if min(budget, proposal_cap, seconds) < 1 or proposal_cap < budget:
        raise ValueError("positive budgets required; proposal cap must be >= budget")
    cases = suite_cases(suite)
    if mode not in ("proposals", "fem", "both"):
        raise ValueError("unknown budget mode")
    modes = ("proposals", "fem") if mode == "both" else (mode,)
    seeds = tuple(seeds if seeds is not None else (SEEDS if suite == "development" else FINAL_SEEDS))
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("seeds must be distinct nonnegative integers")
    if suite == "heldout" and set(seeds) & set(SEEDS):
        raise ValueError("held-out seeds overlap development")
    sources = {method: strategy_source(method) for method in HYPOTHESES}
    if research_run is not None:
        sources["accepted"] = frozen_source(research_run)
    protected = fingerprints()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "config.json", dict(
        suite=suite, modes=modes, budget=budget, proposal_cap=proposal_cap,
        seconds_per_episode=seconds, seeds=seeds, refinement=refinement,
        cases={key: asdict(value) for key, value in cases.items()},
        protected_sha256=protected,
        strategy_sha256={k: hashlib.sha256(v.encode()).hexdigest() for k, v in sources.items()},
    ))
    src_dir = out / "sources"
    src_dir.mkdir()
    for name, source in sources.items():
        (src_dir / (name + ".py")).write_text(source)
    rows = []
    for budget_mode in modes:
        for name, source in sources.items():
            parent = out / budget_mode / name
            parent.mkdir(parents=True)
            for case_id, problem in cases.items():
                for seed in seeds:
                    row = comparison_row(
                        problem, case_id, seed, budget_mode, name, source, budget,
                        proposal_cap, parent / f"{case_id}_{seed}", seconds,
                        refinement=refinement,
                    )
                    rows.append(row)
                    save(out / "episodes.json", rows)
                    with (out / "episodes.tsv").open("a") as handle:
                        writer = csv.DictWriter(handle, row.keys(), delimiter="\t")
                        if len(rows) == 1:
                            writer.writeheader()
                        writer.writerow(row)
                    if fingerprints() != protected:
                        raise ValueError("protected evaluator changed during comparison")
    result = summarize(rows, modes, sources)
    save(out / "summary.json", result)
    with (out / "summary.tsv").open("w") as handle:
        writer = csv.DictWriter(handle, result[0].keys(), delimiter="\t")
        writer.writeheader()
        writer.writerows(result)
    return result
