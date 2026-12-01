"""Validate fine-mesh (0.5 mm) evaluator on Phase 3 frozen policies and run converged SIMP baselines."""
import json
import shutil
import time
from pathlib import Path
from statistics import mean

import numpy as np

from automodsim.engine import episode, normalize, save
from automodsim.problems import CASES, DEV, SEEDS, Problem
from automodsim.simp import convergence, optimize

OUT = Path(__file__).resolve().parent
RAW = Path("runs/phase4-fine-mesh/validate_and_simp")
if RAW.exists():
    shutil.rmtree(RAW)
RAW.mkdir(parents=True)

POLICIES = {
    "initial": Path("results/autonomous-study/revisions/exp_000/design.py").read_text(),
    "prior": Path("results/autonomous-study/accepted.py").read_text(),
    "run1": Path("results/phase3-replication/run1/accepted.py").read_text(),
    "run2": Path("results/phase3-replication/run2/accepted.py").read_text(),
    "run3": Path("results/phase3-replication/run3/accepted.py").read_text(),
}


def score_dev(name, source, refinement):
    scores = []
    per_case = {}
    t0 = time.monotonic()
    for case_name in DEV:
        problem = CASES[case_name]
        for seed in SEEDS:
            folder = RAW / f"eval_{name}_r{refinement}_{case_name}_{seed}"
            best, trace = episode(
                problem, seed, 5, source, folder, time.monotonic() + 600,
                refinement=refinement,
            )
            key = f"{case_name}_{seed}"
            if best is None:
                per_case[key] = None
            else:
                per_case[key] = best["score"]
                scores.append(normalize(problem, best["score"]))
    return dict(
        refinement=refinement,
        normalized_mean=mean(scores) if len(scores) == len(DEV) * len(SEEDS) else None,
        per_case=per_case,
        seconds=time.monotonic() - t0,
    )


eval_rows = {}
for name, source in POLICIES.items():
    r1 = score_dev(name, source, 1)
    r2 = score_dev(name, source, 2)
    eval_rows[name] = dict(coarse=r1, fine=r2)
    print(f"Policy {name}: coarse={r1['normalized_mean']:.6f}, fine={r2['normalized_mean']:.6f}", flush=True)

save(OUT / "evaluator_check.json", eval_rows)

BLIND_CASES = {
    "A": Problem("cantilever_3d", (12, 6, 3), young=82000, force=12, fraction=0.72),
    "B": Problem("multi_load", (11, 4, 5), young=62000, force=9, fraction=0.77),
}
CHECKPOINTS = (5, 12, 25, 50)

simp_results = {}
for label, problem in BLIND_CASES.items():
    simp_dir = RAW / f"simp_{label}"
    t0 = time.monotonic()
    optimize(problem, simp_dir, 50)
    total_sec = time.monotonic() - t0
    trace = json.loads((simp_dir / "trace.json").read_text())
    cache = {}
    checkpoints = {}
    for k in CHECKPOINTS:
        best_step = min(trace[:k], key=lambda r: r["binary_compliance"])
        step_idx = best_step["step"]
        if step_idx not in cache:
            with np.load(simp_dir / f"step_{step_idx:03d}" / "fields.npz", allow_pickle=False) as f:
                mask = f["mask"]
            fine_row = convergence(
                problem, mask, RAW / f"simp_{label}_audit_{step_idx}", levels=(2,)
            )[0]
            cache[step_idx] = fine_row["compliance"]
        checkpoints[str(2 * k)] = dict(
            iterations=k,
            total_fem_calls=2 * k,
            best_step=step_idx,
            coarse_compliance=best_step["binary_compliance"],
            fine_compliance=cache[step_idx],
        )
    simp_results[label] = dict(
        total_seconds_50_iters=total_sec,
        checkpoints=checkpoints,
    )
    print(f"SIMP {label} done in {total_sec:.2f}s:", checkpoints, flush=True)

save(OUT / "simp_baseline.json", simp_results)
print("Saved evaluator_check.json and simp_baseline.json")
