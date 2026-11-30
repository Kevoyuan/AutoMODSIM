"""Experimental long-horizon coding-agent campaign; reuse the protected FEM episode.

One ledger is authoritative. A started experiment reserves its whole proposal/FEM
cap before any editor or solver work. A crash forfeits that reservation, not the
incumbent or prior evidence. This is a trusted-local POSIX controller, not a sandbox.
"""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from . import engine
from .problems import CASES, DEV, SEEDS

SCHEMA = "automodsim.campaign.v1"
EPISODES = tuple((name, seed) for name in DEV for seed in SEEDS)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def specification_digest(config, program, initial):
    payload = json.dumps(dict(config=config, program=program, initial=initial),
                         sort_keys=True, separators=(",", ":"), allow_nan=False)
    return digest(payload.encode("utf-8"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path, text):
    # Atomic derived views, using the same directory as the destination.
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False) as handle:
            tmp = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


@contextmanager
def locked(out):
    with (out / ".campaign.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("campaign already has an active writer") from exc
        yield


def protection():
    return dict(engine=engine.fingerprints(), campaign=digest(Path(__file__).read_bytes()),
                editor=digest((engine.PACKAGE / "codex_editor.py").read_bytes()))


def initialize(out, *, budget, total, iterations, experiment_seconds, agent,
               agent_env=(), initial=None, program=None):
    if min(budget, total, iterations, experiment_seconds) < 1:
        raise ValueError("campaign budgets must be positive")
    if total < budget * len(EPISODES):
        raise ValueError("budget cannot fund one full development suite")
    if not agent or any(not isinstance(x, str) or not x for x in agent):
        raise ValueError("an external coding-agent command is required")
    if any(not name.isidentifier() for name in agent_env):
        raise ValueError("agent-env accepts variable names only")
    source = Path(initial).read_text(encoding="utf-8") if initial else engine.strategy_source("numerical")
    instruction = (Path(program).read_text(encoding="utf-8") if program else
                   engine.ASSETS.joinpath("program.md").read_text(encoding="utf-8"))
    import numpy
    import scipy
    config = dict(schema=SCHEMA, candidates_per_case=budget, total_fem_budget=total,
                  iterations=iterations, experiment_seconds=experiment_seconds,
                  agent=list(agent), agent_env=list(agent_env), seeds=list(SEEDS),
                  cases=[asdict(CASES[name]) for name in DEV],
                  protected_sha256=engine.fingerprints(), protection=protection(),
                  python=sys.version, numpy=numpy.__version__, scipy=scipy.__version__)
    # JSON-normalize tuples in the case contract before persisting.
    config = json.loads(json.dumps(config))
    out.mkdir(parents=True, exist_ok=False)
    with locked(out):
        engine.save(out / "campaign.json", dict(config=config, program=instruction,
                    initial=source, spec_sha256=specification_digest(config, instruction, source),
                    records=[], pending=None, sealed=False))
    return out


def trace_files(folder):
    expected = {f"{name}_{seed}/trace.json" for name, seed in EPISODES}
    found = {str(p.relative_to(folder)): digest(p.read_bytes())
             for p in folder.glob("*/trace.json")}
    if not set(found) <= expected:
        raise ValueError("unexpected experiment trace path")
    return found


def observed(folder, hashes, budget):
    calls = 0
    for name in hashes:
        trace = read(folder / name)
        if not isinstance(trace, list) or len(trace) > budget:
            raise ValueError("trace exceeds proposal budget")
        for row in trace:
            charge = row["fem_calls"]
            if type(charge) is not int or charge not in (0, 1):
                raise ValueError("invalid FEM trace charge")
            calls += charge
    return calls


def incumbent(state):
    return next((r for r in reversed(state["records"]) if r["decision"] == "keep"), None)


def used(state):
    return sum(r["budget_charge"] for r in state["records"])


def verify(out, state):
    config = state["config"]
    if state.get("spec_sha256") != specification_digest(config, state["program"], state["initial"]):
        raise ValueError("frozen campaign specification changed")
    import numpy
    import scipy
    if (config["schema"] != SCHEMA or config["protection"] != protection()
            or config["protected_sha256"] != engine.fingerprints()
            or config["python"] != sys.version
            or config["numpy"] != numpy.__version__ or config["scipy"] != scipy.__version__
            or config["seeds"] != list(SEEDS)
            or config["cases"] != json.loads(json.dumps([asdict(CASES[n]) for n in DEV]))):
        raise ValueError("campaign evaluator or environment changed")
    cap = config["candidates_per_case"] * len(EPISODES)
    winner = None
    for i, record in enumerate(state["records"]):
        exp_id = f"exp_{i:03d}"
        folder = out / exp_id
        if (record["id"] != exp_id or record["parent"] != winner
                or digest((folder / "design.py").read_bytes()) != record["source_sha256"]
                or digest((folder / "hypothesis.md").read_bytes()) != record["hypothesis_sha256"]
                or trace_files(folder) != record["trace_sha256"]
                or read(folder / "metrics.json") != record
                or observed(folder, record["trace_sha256"], config["candidates_per_case"]) != record["fem_calls"]
                or not 0 <= record["fem_calls"] <= record["budget_charge"] <= cap):
            raise ValueError("committed campaign evidence changed: " + exp_id)
        if record["decision"] == "keep":
            winner = exp_id
    pending = state["pending"]
    if pending and (pending["id"] != f"exp_{len(state['records']):03d}"
                    or pending["parent"] != winner or pending["reserved"] != cap or state["sealed"]):
        raise ValueError("invalid pending experiment")
    if (used(state) + (pending["reserved"] if pending else 0) > config["total_fem_budget"]
            or len(state["records"]) + bool(pending) > config["iterations"]):
        raise ValueError("campaign budget exceeded")
    # Reject orphan experiment folders rather than guessing their provenance.
    allowed = {r["id"] for r in state["records"]}
    if pending:
        allowed.add(pending["id"])
    if any(p.name not in allowed for p in out.glob("exp_*")):
        raise ValueError("orphan experiment directory")


def views(out, state, stop):
    winner = incumbent(state)
    config = state["config"]
    engine.save(out / "config.json", config)
    write_text(out / "program.md", state["program"])
    engine.save(out / "history.json", state["records"])
    if winner:
        write_text(out / "accepted.py", (out / winner["id"] / "design.py").read_text(encoding="utf-8"))
    summary = dict(winner=winner["id"] if winner else None,
                   status="complete" if state["sealed"] else "paused",
                   stop=stop, experiments=len(state["records"]),
                   fem_calls=sum(r["fem_calls"] for r in state["records"]),
                   budget_charge=used(state),
                   uncertain_fem_budget=sum(r["budget_charge"]-r["fem_calls"] for r in state["records"]),
                   remaining_fem_budget=config["total_fem_budget"]-used(state),
                   completed_external=sum(r["strategy"]=="external" and r["score"] is not None
                                          for r in state["records"]))
    engine.save(out / "summary.json", summary)
    return summary


def commit(out, state, *, error, score=None, cases=(), uncertain=False):
    pending = state["pending"]
    folder = out / pending["id"]
    hashes = trace_files(folder)
    calls = observed(folder, hashes, state["config"]["candidates_per_case"])
    winner = incumbent(state)
    keep = (error is None and score is not None and math.isfinite(score)
            and (winner is None or score < winner["score"]-1e-9))
    charge = pending["reserved"] if uncertain else calls
    record = dict(id=pending["id"], parent=pending["parent"], strategy=pending["strategy"],
                  decision="keep" if keep else "discard", error=error,
                  score=score if error is None else None, cases=list(cases),
                  hypothesis=(folder / "hypothesis.md").read_text(encoding="utf-8").strip(),
                  hypothesis_sha256=digest((folder / "hypothesis.md").read_bytes()),
                  source_sha256=digest((folder / "design.py").read_bytes()),
                  trace_sha256=hashes, fem_calls=calls, budget_charge=charge,
                  cumulative_fem=sum(r["fem_calls"] for r in state["records"])+calls,
                  cumulative_budget_charge=used(state)+charge)
    engine.save(folder / "metrics.json", record)
    state["records"].append(record)
    state["pending"] = None
    engine.save(out / "campaign.json", state)


def recover(out, state):
    pending = state["pending"]
    folder = out / pending["id"]
    folder.mkdir(exist_ok=True)
    if not (folder / "design.py").exists():
        parent = pending["parent"]
        source = (out / parent / "design.py").read_text(encoding="utf-8") if parent else state["initial"]
        write_text(folder / "design.py", source)
    if not (folder / "hypothesis.md").exists():
        write_text(folder / "hypothesis.md", "Interrupted before hypothesis was recorded.\n")
    metrics = folder / "metrics.json"
    if metrics.exists() and not (folder / "uncommitted-metrics.json").exists():
        write_text(folder / "uncommitted-metrics.json", metrics.read_text(encoding="utf-8"))
    commit(out, state, error="interrupted before ledger commit", uncertain=True)


def edit(out, state, folder, deadline):
    config = state["config"]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        write_text(work / "design.py", (folder / "design.py").read_text(encoding="utf-8"))
        write_text(work / "program.md", state["program"])
        engine.save(work / "history.json", state["records"])
        # Recent detailed traces; all aggregate decisions remain in history.
        evidence = []
        for record in state["records"][-8:]:
            evidence.append(dict(experiment=record["id"], traces={
                Path(name).parent.name: read(out / record["id"] / name)
                for name in record["trace_sha256"]}))
        engine.save(work / "evidence.json", evidence)
        try:
            engine.invoke(config["agent"], work, deadline,
                          extra_env=config["agent_env"], redact_failure=True)
        finally:
            for name in ("design.py", "hypothesis.md"):
                path = work / name
                if path.is_file():
                    write_text(folder / name, path.read_text(encoding="utf-8"))
        if not (work / "design.py").is_file() or not (work / "hypothesis.md").is_file():
            raise ValueError("editor must return design.py and hypothesis.md")
    if not (folder / "hypothesis.md").read_text(encoding="utf-8").strip():
        raise ValueError("empty research hypothesis")
    source_hash = digest((folder / "design.py").read_bytes())
    if source_hash in {r["source_sha256"] for r in state["records"]}:
        raise ValueError("identical source already attempted")


def advance(out, *, session_experiments=3, session_seconds=600, seal=False):
    out = Path(out)
    if min(session_experiments, session_seconds) < 1:
        raise ValueError("session limits must be positive")
    with locked(out):
        state = read(out / "campaign.json")
        verify(out, state)
        config = state["config"]
        if state["sealed"]:
            if not seal:
                raise ValueError("campaign is sealed; start a new campaign")
            return views(out, state, "sealed"), 0
        if state["pending"]:
            recover(out, state)
        if seal:
            if not incumbent(state) or not any(r["strategy"]=="external" and r["score"] is not None
                                                for r in state["records"]):
                raise ValueError("seal requires a feasible baseline and a fully evaluated external revision")
            state["sealed"] = True
            engine.save(out / "campaign.json", state)
            return views(out, state, "sealed"), 0
        cap = config["candidates_per_case"] * len(EPISODES)
        deadline = time.monotonic() + session_seconds
        stop, code = "session experiment limit", 0
        for _ in range(session_experiments):
            if len(state["records"]) >= config["iterations"]:
                stop = "campaign experiment limit"
                break
            if config["total_fem_budget"] - used(state) < cap:
                stop = "insufficient FEM budget for full suite"
                break
            if time.monotonic() >= deadline:
                stop = "session wall-clock limit"
                break
            winner = incumbent(state)
            exp_id = f"exp_{len(state['records']):03d}"
            state["pending"] = dict(id=exp_id, parent=winner["id"] if winner else None,
                                    strategy="external" if winner else "initial", reserved=cap)
            # This write MUST precede any experiment directory, editor or solve.
            engine.save(out / "campaign.json", state)
            folder = out / exp_id
            folder.mkdir()
            source = (out / winner["id"] / "design.py").read_text(encoding="utf-8") if winner else state["initial"]
            write_text(folder / "design.py", source)
            write_text(folder / "hypothesis.md", ("Editor did not complete a hypothesis." if winner else
                       "Measure the fixed starting algorithm.") + "\n")
            exp_deadline = min(deadline, time.monotonic()+config["experiment_seconds"])
            error, uncertain, scores, cases = None, False, [], []
            try:
                if winner:
                    edit(out, state, folder, exp_deadline)
                source = (folder / "design.py").read_text(encoding="utf-8")
                for name, seed in EPISODES:
                    best, trace = engine.episode(CASES[name], seed, config["candidates_per_case"],
                                                 source, folder/f"{name}_{seed}", exp_deadline)
                    cases.append(dict(case=name, seed=seed, best=best["score"] if best else None,
                                      proposals=len(trace), fem_calls=sum(r["fem_calls"] for r in trace)))
                    if best and len(trace)==config["candidates_per_case"]:
                        scores.append(engine.normalize(CASES[name], best["score"]))
                if len(scores)!=len(EPISODES) or not all(math.isfinite(x) for x in scores):
                    error = "incomplete or infeasible development suite"
            except (TimeoutError, subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                error, uncertain = type(exc).__name__ + ": " + str(exc), True
            except ValueError as exc:
                error = "ValueError: " + str(exc)
            # Fail closed on protected changes; leave the reservation pending.
            verify(out, state)
            commit(out, state, error=error, cases=cases, uncertain=uncertain,
                   score=sum(scores)/len(scores) if error is None and scores else None)
            views(out, state, "experiment committed")
            if uncertain:
                stop, code = "interrupted experiment", 1
                break
            if not incumbent(state):
                stop, code = "no feasible baseline", 1
                break
        return views(out, state, stop), code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--resume", action="store_true")
    modes.add_argument("--seal", action="store_true")
    parser.add_argument("--budget", type=int)
    parser.add_argument("--fem-budget", type=int)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--experiment-seconds", type=int)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--program", type=Path)
    parser.add_argument("--agent-env", action="append")
    parser.add_argument("--session-experiments", type=int, default=3)
    parser.add_argument("--session-seconds", type=int, default=600)
    parser.add_argument("--agent-command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    settings = (args.budget, args.fem_budget, args.iterations, args.experiment_seconds,
                args.initial, args.program, args.agent_env, args.agent_command)
    if (args.resume or args.seal) and any(x is not None for x in settings):
        parser.error("resume/seal cannot change frozen campaign settings")
    try:
        if not (args.resume or args.seal):
            initialize(args.out, budget=args.budget if args.budget is not None else 5,
                       total=args.fem_budget if args.fem_budget is not None else 200,
                       iterations=args.iterations if args.iterations is not None else 20,
                       experiment_seconds=args.experiment_seconds if args.experiment_seconds is not None else 180,
                       agent=args.agent_command, agent_env=args.agent_env or (),
                       initial=args.initial, program=args.program)
        result, code = advance(args.out, session_experiments=args.session_experiments,
                               session_seconds=args.session_seconds, seal=args.seal)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f"Campaign unavailable: {exc}\n")
    print(json.dumps(result, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
