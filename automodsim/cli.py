"""Command-line interface for design and algorithm experiments."""

import argparse
from dataclasses import asdict
import json
import hashlib
from pathlib import Path
import sys
import subprocess
import time

import numpy as np
from .engine import HYPOTHESES, episode, run, save, strategy_source
from .fem import evaluate
from .problems import CASES


def evaluate_episode(problem,seed,budget,source,folder,deadline):
    """Preserve partial trace and return an explicit outcome on timeout."""
    error=None
    try:
        best,trace=episode(problem,seed,budget,source,folder,deadline)
    except (TimeoutError,subprocess.TimeoutExpired) as exc:
        error=f"{type(exc).__name__}: {exc}"
        path=folder/"trace.json"
        trace=json.loads(path.read_text()) if path.is_file() else []
        path=folder/"best.json"
        best={"score":json.loads(path.read_text())["compliance"]} if path.is_file() else None
    status=("partial" if best else "failed") if error else ("complete" if best else "failed")
    return dict(status=status,compliance=best["score"] if best else None,
                fem_calls=sum(r["fem_calls"] for r in trace),error=error)


def suite_status(rows):
    if rows and all(r.get("score") is not None and r["completed"]==r["episodes"] for r in rows):
        return "complete"
    return "partial" if any(r.get("score") is not None or r.get("feasible_episodes",0)>0 for r in rows) else "failed"


def main() -> int:
    parser = argparse.ArgumentParser(prog="automodsim")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    commands.add_parser("check-integrations")
    for name in ("benchmark", "optimize", "generate", "research", "demo", "report", "validate"):
        sub = commands.add_parser(name)
        sub.add_argument(
            "--out",
            type=Path,
            default=Path("runs")
            / ("research" if name in ("report", "validate") else name),
        )
        if name in ("benchmark", "optimize", "generate"):
            sub.add_argument("--case", choices=CASES, default="cantilever_3d")
        if name in ("optimize", "generate"):
            sub.add_argument("--strategy", choices=HYPOTHESES, default="random")
            sub.add_argument("--budget", type=int, default=5)
            sub.add_argument("--seed", type=int, default=11)
        if name == "report":
            sub.add_argument("--html", type=Path, help="Export recorded evidence as offline HTML")
            sub.add_argument("--run", type=Path, action="append", help="Additional evidence roots; requires --html")
        if name in ("research", "demo"):
            sub.add_argument("--config", type=Path, help="Versioned unified research configuration (JSON)")
            sub.add_argument(
                "--agent", choices=("heuristic", "coding"), default="heuristic"
            )
            sub.add_argument("--iterations", type=int, default=5)
            sub.add_argument("--budget", type=int, default=5)
            sub.add_argument("--fem-budget", type=int, default=100)
            sub.add_argument("--seconds", type=int, default=240)
            sub.add_argument("--experiment-seconds", type=int, default=90)
            sub.add_argument("--patience", type=int, default=5)
            sub.add_argument("--design", type=Path)
            sub.add_argument(
                "--agent-env", action="append", default=[], metavar="NAME",
                help="Forward an environment variable to the coding editor only; repeat as needed.",
            )
            sub.add_argument("--agent-command", nargs=argparse.REMAINDER)
    comp = commands.add_parser("compare", help="Compare frozen algorithms under common budgets")
    comp.add_argument("--out", type=Path, default=Path("runs/compare"))
    comp.add_argument("--suite", choices=("development", "heldout"), default="heldout")
    comp.add_argument("--mode", choices=("proposals", "fem", "both"), default="both")
    comp.add_argument("--budget", type=int, default=5)
    comp.add_argument("--max-proposals", type=int, default=25)
    comp.add_argument("--seeds", nargs="+", type=int)
    comp.add_argument("--episode-seconds", type=int, default=120)
    comp.add_argument("--research-run", type=Path)
    args = parser.parse_args()
    if args.command in ("research", "demo") and args.config:
        from .pipeline import run_config
        legacy_flags = {"--agent","--iterations","--budget","--fem-budget","--seconds",
                        "--experiment-seconds","--patience","--design","--agent-env","--agent-command"}
        if any(token.split("=",1)[0] in legacy_flags for token in sys.argv[1:]):
            parser.error("--config cannot be combined with legacy research options")
        try:
            result = run_config(args.config,args.out)
        except (ValueError,OSError) as exc:
            parser.error(str(exc))
        print(json.dumps(result,indent=2))
        return 0 if result["status"]=="complete" else 1
    exit_code=0
    if args.command == "compare":
        from .comparison import compare

        try:
            result = compare(
                args.out, suite=args.suite, mode=args.mode, budget=args.budget,
                proposal_cap=args.max_proposals, seeds=args.seeds,
                seconds=args.episode_seconds, research_run=args.research_run,
            )
        except (ValueError, OSError, KeyError) as exc:
            parser.error(str(exc))
        status=suite_status(result)
        save(args.out/"cli_status.json",dict(status=status))
        exit_code=int(status!="complete")
    elif args.command == "prepare":
        result = [asdict(p) for p in CASES.values()]
    elif args.command == "check-integrations":
        from .optional import probe

        result = probe()
    elif args.command == "benchmark":
        p = CASES[args.case]
        result, fields = evaluate(p, p.domain())
        args.out.mkdir(parents=True, exist_ok=False)
        save(args.out / "metrics.json", result)
        np.savez_compressed(args.out / "solid.npz", **fields)
    elif args.command in ("optimize", "generate"):
        if args.budget < 1:
            parser.error("--budget must be positive")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        result=evaluate_episode(
            CASES[args.case],args.seed,args.budget,strategy_source(args.strategy),
            args.out,time.monotonic()+240)
        save(args.out/"summary.json",result)
        exit_code=int(result["status"]!="complete")
    elif args.command == "report":
        if args.html:
            from .dashboard import payload, render
            roots = args.run or [args.out]
            result = str(render(payload(roots),args.html))
        else:
            if args.run:
                parser.error("--run requires --html")
            from .report import render
            result = render(args.out)
    elif args.command == "validate":
        # Explicit final assessment only. Winner is frozen and development memory stays separate.
        config = json.loads((args.out / "config.json").read_text())
        source = (args.out / "accepted.py").read_text()
        from .engine import fingerprints

        summary = json.loads((args.out / "summary.json").read_text())
        if not summary.get("winner") or summary.get("status") != "complete":
            parser.error("research run has no complete accepted strategy")
        winner = json.loads((args.out / summary["winner"] / "metrics.json").read_text())
        if (
            hashlib.sha256(source.encode()).hexdigest() != winner["source_sha256"]
            or fingerprints() != config["protected_sha256"]
        ):
            parser.error(
                "accepted strategy or evaluation harness changed after development"
            )
        dest = args.out / "final"
        dest.mkdir()
        results = []
        for name in ("bracket_3d", "multi_load"):
            row=evaluate_episode(CASES[name],47,config["candidates_per_case"],
                                 source,dest/name,time.monotonic()+120)
            results.append(dict(case=name,seed=47,**row))
        save(dest / "summary.json", results)
        status="complete" if all(r["status"]=="complete" for r in results) else (
            "partial" if any(r["compliance"] is not None for r in results) else "failed")
        save(dest/"cli_status.json",dict(status=status))
        exit_code=int(status!="complete")
        result = results
    else:
        if (args.agent == "coding") != bool(args.agent_command):
            parser.error("coding mode requires --agent-command")
        if args.agent_env and args.agent != "coding":
            parser.error("--agent-env requires coding mode")
        if any(not name.isidentifier() for name in args.agent_env):
            parser.error("--agent-env takes variable names, not values")
        default_design = Path("design.py")
        initial = args.design or (default_design if default_design.exists() else None)
        result = run(
            args.out,
            args.iterations,
            args.budget,
            args.fem_budget,
            args.seconds,
            args.patience,
            args.agent_command,
            initial,
            args.experiment_seconds,
            agent_env=args.agent_env,
        )
        if args.command == "demo" and result["status"] == "complete":
            try:
                from .report import render

                render(args.out)
            except ModuleNotFoundError as exc:
                if exc.name != "matplotlib":
                    raise
        exit_code = int(result["status"] != "complete")
    print(json.dumps(result, indent=2))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
