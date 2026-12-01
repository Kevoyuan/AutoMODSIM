"""Archive Phase 4 Codex runs, evaluate blind Cases A & B at 0.5 mm, and write report."""
import hashlib
import json
import shutil
import time
from pathlib import Path
from statistics import mean

import numpy as np

from automodsim.comparison import frozen_source
from automodsim.engine import episode, normalize, save
from automodsim.problems import CASES, DEV, SEEDS, Problem
from automodsim.simp import convergence

STUDY = Path(__file__).resolve().parent
RAW = Path("runs/phase4-fine-mesh")


def read(path):
    return json.loads(Path(path).read_text())


def trial(label, problem, seed, source, cap):
    path = RAW / label
    record = STUDY / f"{label}.json"
    if record.exists():
        return read(record)
    if path.exists():
        shutil.rmtree(path)
    start = time.monotonic()
    best, trace = episode(problem, seed, 4 * cap, source, path, start + 3600, fem_limit=cap)
    fine = None
    if best:
        with np.load(path / "best.npz", allow_pickle=False) as archive:
            fine = convergence(problem, archive["mask"], path / "audit", levels=(2,))[0]["compliance"]
    row = dict(
        seed=seed,
        cap=cap,
        calls=sum(t["fem_calls"] for t in trace),
        attempts=len(trace),
        feasible=sum(t["feasible"] for t in trace),
        coarse=best["score"] if best else None,
        fine=fine,
        seconds=time.monotonic() - start,
        sha256=hashlib.sha256(source.encode()).hexdigest(),
    )
    save(record, row)
    return row


initial = Path("results/autonomous-study/revisions/exp_000/design.py").read_text()
sources = {
    "initial": initial,
    "phase3-best": Path("results/phase3-replication/run3/accepted.py").read_text(),
}
traj_rows = []
for i in range(1, 4):
    name = f"run{i}"
    evidence = RAW / name / "evidence"
    h = read(evidence / "history.json")
    summary = read(evidence / "summary.json")
    assert (evidence / "exp_000" / "design.py").read_text() == initial
    dest = STUDY / name
    dest.mkdir(exist_ok=True)
    for f in ("config.json", "history.json", "summary.json"):
        shutil.copy(evidence / f, dest / f)
    for row in h:
        exp = dest / row["id"]
        exp.mkdir(exist_ok=True)
        for f in ("design.py", "hypothesis.md", "metrics.json"):
            if (evidence / row["id"] / f).exists():
                shutil.copy(evidence / row["id"] / f, exp / f)
        assert hashlib.sha256((exp / "design.py").read_bytes()).hexdigest() == row["source_sha256"]
    if summary["status"] == "complete":
        sources[f"phase4-{name}"] = frozen_source(evidence)
        (dest / "accepted.py").write_text(sources[f"phase4-{name}"])
    scored = [r for r in h[1:] if r["score"] is not None and not r["error"]]
    kept = [r for r in h if r["decision"] == "keep"]
    gain = 100 * (1 - kept[-1]["score"] / h[0]["score"])
    portfolio = mean(
        normalize(
            CASES[n],
            min(
                c["best"]
                for r in h
                for c in r["cases"]
                if c["case"] == n and c["seed"] == s and c["best"] is not None
            ),
        )
        for n in DEV
        for s in SEEDS
    )
    traj_rows.append(
        dict(
            run=name,
            attempted=len(h) - 1,
            scored=len(scored),
            kept=len(kept) - 1,
            dev_start=h[0]["score"],
            dev_end=kept[-1]["score"],
            dev_gain_pct=gain,
            fem_calls=summary["fem_calls"],
            portfolio=portfolio,
            winner=summary["winner"],
        )
    )

eval_check = read(STUDY / "evaluator_check.json")
simp_data = read(STUDY / "simp_baseline.json")

cases = {
    "A": Problem("cantilever_3d", (12, 6, 3), young=82000, force=12, fraction=0.72),
    "B": Problem("multi_load", (11, 4, 5), young=62000, force=9, fraction=0.77),
}

blind_rows = []
refs = None
for name, source in sources.items():
    scores = []
    per_case = {}
    for k, p in cases.items():
        rows = [trial(f"blind-{name}-{k}-{s}", p, s, source, 25) for s in (53, 83)]
        vals = [r["fine"] for r in rows]
        m = mean(vals) if all(v is not None for v in vals) else float("nan")
        scores.append(m)
        per_case[k] = dict(mean_fine=m, seeds=rows)
    if name == "initial":
        refs = scores
    blind_rows.append(
        dict(
            method=name,
            A=scores[0],
            B=scores[1],
            A_vs_initial_pct=100 * (scores[0] / refs[0] - 1),
            B_vs_initial_pct=100 * (scores[1] / refs[1] - 1),
            details=per_case,
        )
    )

for label, calls_key in (("simp-24", "24"), ("simp-100", "100")):
    a = simp_data["A"]["checkpoints"][calls_key]["fine_compliance"]
    b = simp_data["B"]["checkpoints"][calls_key]["fine_compliance"]
    blind_rows.append(
        dict(
            method=label,
            A=a,
            B=b,
            A_vs_initial_pct=100 * (a / refs[0] - 1),
            B_vs_initial_pct=100 * (b / refs[1] - 1),
        )
    )

save(STUDY / "summary.json", dict(evaluator_check=eval_check, trajectories=traj_rows, blind=blind_rows))

lines = [
    "# Phase 4: Fine-Mesh Evaluator (`--refinement 2`) & Converged SIMP Study",
    "",
    "## 1. Evaluator Sanity Check (Phase 3 Frozen Policies on DEV)",
    "",
    "Scoring the frozen Phase 3 policies (`budget=5`, `cantilever_2d` & `cantilever_3d`, seeds 11 & 29) under both 1.0 mm (`refinement=1`) and 0.5 mm (`refinement=2`):",
    "",
    "| Policy | Coarse score (1.0 mm) | Fine score (0.5 mm) | Fine vs initial |",
    "| --- | ---: | ---: | ---: |",
]
init_fine = eval_check["initial"]["fine"]["normalized_mean"]
for name in ("initial", "prior", "run1", "run2", "run3"):
    c = eval_check[name]["coarse"]["normalized_mean"]
    f = eval_check[name]["fine"]["normalized_mean"]
    lines.append(f"| {name} | {c:.6f} | {f:.6f} | {100 * (f / init_fine - 1):+.2f}% |")

lines += [
    "",
    "On the 1.0 mm grid, `run2` ranked ahead of `run3` (`1.262547` vs `1.272267`), whereas on 0.5 mm `run3` ranked best (`1.424438` vs `1.439932`), matching `run3`'s blind Case B advantage.",
    "",
    "## 2. Phase 4 Live Codex Trajectories (`--refinement 2`, 0.5 mm)",
    "",
    "| Run | Rounds attempted | Rounds scored | Kept | Fine dev start | Fine dev end | Fine dev gain | FEM calls | Winner |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
]
for r in traj_rows:
    lines.append(
        f"| {r['run']} | {r['attempted']} | {r['scored']} | {r['kept']} | "
        f"{r['dev_start']:.6f} | {r['dev_end']:.6f} | {r['dev_gain_pct']:.2f}% | {r['fem_calls']} | {r['winner']} |"
    )

lines += [
    "",
    "## 3. Blind Fine-Mesh Comparison (Cases A & B, 0.5 mm)",
    "",
    "Search policies receive 25 charged solves per (case, seed) over seeds 53 and 83 (100-proposal cap); each selected geometry is evaluated at half mesh spacing (`level=2`). `simp-24` and `simp-100` report deterministic SIMP after 12 and 50 iterations (24 and 100 total soft+binary solves).",
    "",
    "| Method | Case A fine compliance | Case B fine compliance | A vs initial | B vs initial |",
    "| --- | ---: | ---: | ---: | ---: |",
]
for r in blind_rows:
    lines.append(
        f"| {r['method']} | {r['A']:.6g} | {r['B']:.6g} | "
        f"{r['A_vs_initial_pct']:+.2f}% | {r['B_vs_initial_pct']:+.2f}% |"
    )

lines.append("")
(STUDY / "README.md").write_text("\n".join(lines))
print("\n".join(lines))
