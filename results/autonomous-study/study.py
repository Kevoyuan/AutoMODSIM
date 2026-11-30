"""Run from repository root with PYTHONPATH=. after installing AutoMODSIM."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from automodsim.comparison import frozen_source
from automodsim.engine import episode
from automodsim.problems import CASES, Problem
from automodsim.simp import convergence, optimize

ROOT = Path("runs/phase3-codex")
STUDY = Path("results/autonomous-study")
CASES_TO_TEST = {
    "development": CASES["cantilever_3d"],
    "slender": Problem("cantilever_3d", (13, 5, 3), young=110000, fraction=.68, force=14),
    "biaxial": Problem("multi_load", (9, 5, 5), young=55000, poisson=.27, fraction=.80, force=7),
}


def run(method):
    evidence = ROOT / "evidence"
    source = None
    if method == "winner":
        source = frozen_source(evidence)
    if method == "initial":
        source = (evidence / "exp_000/design.py").read_text()
    for case, problem in CASES_TO_TEST.items():
        budgets = (10, 25, 50, 100) if case == "development" else (25,)
        for cap in budgets:
            seeds = [None] if method == "simp" else ([11, 29] if case == "development" else [43, 71])
            for seed in seeds:
                key = f"{case}-{cap}-{method}-{seed}"
                result = STUDY / (key + ".json")
                if result.exists():
                    continue
                work = ROOT / "validation" / key
                work.mkdir(parents=True, exist_ok=True)
                start = time.monotonic()
                if method == "simp":
                    data = optimize(problem, work / "run", cap // 2)
                    calls = data["total_fem_calls"]
                    attempts = feasible = cap // 2
                    score = data["best"]["compliance"]
                else:
                    best, trace = episode(problem, seed, cap * 4, source, work / "run",
                                          start + 3600, fem_limit=cap)
                    calls = sum(r["fem_calls"] for r in trace)
                    attempts = len(trace)
                    feasible = sum(bool(r["feasible"]) for r in trace)
                    score = best["score"] if best else None
                runtime = time.monotonic() - start
                fine = None
                if score is not None:
                    with np.load(work / "run/best.npz") as archive:
                        fine = convergence(problem, archive["mask"], work / "audit", levels=(2,))[0]["compliance"]
                result.write_text(json.dumps(dict(case=case,cap=cap,method=method,seed=seed,
                    calls=calls,attempts=attempts,feasible=feasible,seconds=runtime,
                    compliance=score,fine_compliance=fine,
                    source_sha256=hashlib.sha256(source.encode()).hexdigest() if source else None),indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=["initial", "winner", "simp"])
    run(parser.parse_args().method)
