"""Archive Phase 6 load-aware subagent runs, run 5-seed blind evaluation, and write report."""
import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from toporesearch.comparison import frozen_source
from toporesearch.engine import episode, normalize, save, strategy_source
from toporesearch.problems import CASES, DEV, SEEDS, Problem
from toporesearch.simp import convergence

STUDY = Path(__file__).resolve().parent
RAW = Path("runs/phase6-load-aware")
BLIND_SEEDS = (47, 53, 67, 71, 83)
T_CRIT_DF4 = 2.7764451051977987


def read(path):
    return json.loads(Path(path).read_text())


def stats_ci(values):
    n = len(values)
    m = mean(values)
    sd = stdev(values) if n > 1 else 0.0
    half = T_CRIT_DF4 * sd / math.sqrt(n) if n == 5 else 0.0
    return dict(mean=m, sd=sd, ci95_low=m - half, ci95_high=m + half, ci95_half=half, values=values)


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


initial = strategy_source("random")
sources = {}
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
        src = frozen_source(evidence)
        sources[f"phase6-{name}"] = (src, 25)
        (dest / "accepted.py").write_text(src)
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
            status=summary["status"],
        )
    )

phase5_summary = read("results/phase5-multiload-dev/summary.json")
ctrl_dev = phase5_summary["random_control_dev"]
prior_blind = {r["method"]: r for r in phase5_summary["blind"]}
refs = (prior_blind["initial-25"]["A"]["mean"], prior_blind["initial-25"]["B"]["mean"])

cases = {
    "A": Problem("cantilever_3d", (12, 6, 3), young=82000, force=12, fraction=0.72, load_axes=(1,)),
    "B": Problem("multi_load", (11, 4, 5), young=62000, force=9, fraction=0.77, load_axes=(1, 2)),
}

blind_rows = [
    prior_blind["initial-25"],
    prior_blind["initial-80"],
    prior_blind["phase4-best"],
    prior_blind["phase5-run2"],
    prior_blind["phase5-run3"],
]

for name, (source, cap) in sources.items():
    case_stats = {}
    for k, p in cases.items():
        rows = [trial(f"blind-{name}-{k}-{s}", p, s, source, cap) for s in BLIND_SEEDS]
        vals = [r["fine"] for r in rows]
        st = stats_ci(vals) if all(v is not None for v in vals) else None
        case_stats[k] = dict(stats=st, seeds=rows, complete=st is not None)
    a_mean = case_stats["A"]["stats"]["mean"] if case_stats["A"]["complete"] else float("nan")
    b_mean = case_stats["B"]["stats"]["mean"] if case_stats["B"]["complete"] else float("nan")
    blind_rows.append(
        dict(
            method=name,
            fem_cap=cap,
            A=case_stats["A"]["stats"],
            B=case_stats["B"]["stats"],
            A_vs_initial_pct=100 * (a_mean / refs[0] - 1),
            B_vs_initial_pct=100 * (b_mean / refs[1] - 1),
            details=case_stats,
        )
    )

blind_rows.append(prior_blind["simp-24"])
blind_rows.append(prior_blind["simp-100"])

save(STUDY / "summary.json", dict(trajectories=traj_rows, blind=blind_rows))

lines = [
    "# Phase 6: Load-Axis Conditioning (`load_axes`) & Model-Agnostic Exchange Study",
    "",
    "## 1. Phase 6 Subagent Trajectories (`DEV` with `load_axes`, 0.5 mm)",
    "",
    f"Three independent isolated subagents ran sequentially via `toporesearch exchange-editor` (zero OpenAI Codex CLI usage) across 5 revisions (`--iterations 6`, `--refinement 2`). Matched 480-solve `random` control = `{ctrl_dev['normalized_mean']:.6f}`.",
    "",
    "| Run | Rounds attempted | Rounds scored | Kept | Fine dev start | Fine dev end | Fine dev gain | Best portfolio | FEM calls | Winner |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
]
for r in traj_rows:
    lines.append(
        f"| {r['run']} | {r['attempted']} | {r['scored']} | {r['kept']} | "
        f"{r['dev_start']:.6f} | {r['dev_end']:.6f} | {r['dev_gain_pct']:.2f}% | "
        f"{r['portfolio']:.6f} | {r['fem_calls']} | {r['winner']} |"
    )

lines += [
    "",
    "## 2. 5-Seed Blind Fine-Mesh Comparison (Cases A & B, Seeds 47/53/67/71/83, 0.5 mm)",
    "",
    "| Method | Solves/pair | Case A (mean ± 95% CI) | Case B (mean ± 95% CI) | A vs initial-25 | B vs initial-25 |",
    "| --- | ---: | ---: | ---: | ---: | ---: |",
]
for r in blind_rows:
    a, b = r["A"], r["B"]
    a_str = f"{a['mean']:.6g} ± {a['ci95_half']:.4g}" if a.get("ci95_half") else f"{a['mean']:.6g} (det.)"
    b_str = f"{b['mean']:.6g} ± {b['ci95_half']:.4g}" if b.get("ci95_half") else f"{b['mean']:.6g} (det.)"
    lines.append(
        f"| {r['method']} | {r['fem_cap']} | {a_str} | {b_str} | "
        f"{r['A_vs_initial_pct']:+.2f}% | {r['B_vs_initial_pct']:+.2f}% |"
    )

lines.append("")
(STUDY / "README.md").write_text("\n".join(lines))
print("\n".join(lines))
