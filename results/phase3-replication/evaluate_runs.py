"""From the repository root run with PYTHONPATH=. after the three research runs."""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from statistics import mean

import numpy as np
from automodsim.comparison import frozen_source
from automodsim.engine import episode, normalize
from automodsim.problems import CASES, DEV, SEEDS, Problem
from automodsim.simp import convergence

study = Path(__file__).resolve().parent
raw = Path("runs/phase3-replication")
prior = Path("results/autonomous-study")
initial = (prior / "revisions/exp_000/design.py").read_text()


def read(path):
    return json.loads(path.read_text())


def trial(label, problem, seed, source, cap, audit):
    path = raw / label
    record = study / (label + ".json")
    if record.exists():
        return read(record)
    start = time.monotonic()
    best, trace = episode(problem, seed, 4*cap, source, path, start+3600, fem_limit=cap)
    fine = None
    if audit and best:
        with np.load(path / "best.npz") as archive:
            fine = convergence(problem, archive["mask"], path / "audit", levels=(2,))[0]["compliance"]
    row = dict(seed=seed, cap=cap, calls=sum(t["fem_calls"] for t in trace), attempts=len(trace),
               feasible=sum(t["feasible"] for t in trace), coarse=best["score"] if best else None,
               fine=fine, seconds=time.monotonic()-start, sha256=hashlib.sha256(source.encode()).hexdigest())
    record.write_text(json.dumps(row,indent=2))
    return row


if sys.argv[1] == "control":
    for name in DEV:
        for seed in SEEDS:
            trial(f"control-{name}-{seed}", CASES[name],seed,initial,105,False)
    sys.exit()

sources = {"initial": initial, "prior": (prior/"accepted.py").read_text()}
lines = ["# Phase 3 replication", "", "|Run|Rounds attempted|Rounds scored|Kept|Development gain|FEM|Best observed normalized score¹|", "|---|---:|---:|---:|---:|---:|---:|"]
controls = [read(study/f"control-{n}-{s}.json") for n in DEV for s in SEEDS]
baseline_score = mean(normalize(CASES[n],r["coarse"]) for n,r in zip([n for n in DEV for _ in SEEDS],controls))
for i in range(1,4):
    name = f"run{i}"
    evidence = raw/name/"evidence"
    h = read(evidence/"history.json")
    summary = read(evidence/"summary.json")
    assert (evidence/"exp_000/design.py").read_text()==initial
    dest=study/name
    dest.mkdir(exist_ok=True)
    for f in ("config.json","history.json","summary.json"):
        shutil.copy(evidence/f,dest/f)
    for row in h:
        exp=dest/row["id"]
        exp.mkdir(exist_ok=True)
        for f in ("design.py","hypothesis.md","metrics.json"):
            if (evidence/row["id"]/f).exists():
                shutil.copy(evidence/row["id"]/f, exp/f)
        assert hashlib.sha256((exp/"design.py").read_bytes()).hexdigest()==row["source_sha256"]
    if summary["status"]=="complete":
        sources[name]=frozen_source(evidence)
        (dest/"accepted.py").write_text(sources[name])
    scored=[r for r in h[1:] if r["score"] is not None and not r["error"]]
    kept=[r for r in h if r["decision"]=="keep"]
    gain=100*(1-kept[-1]["score"]/h[0]["score"])
    portfolio=mean(normalize(CASES[n],min(c["best"] for r in h for c in r["cases"] if c["case"]==n and c["seed"]==s and c["best"] is not None)) for n in DEV for s in SEEDS)
    lines.append(f"|{name}|{len(h)-1}|{len(scored)}|{len(kept)-1}|{gain:.2f}%|{summary['fem_calls']}|{portfolio:.5f}|")
lines+=["",f"¹ Best feasible design across revisions for each case/seed. Continuous fixed heuristic scored {baseline_score:.5f} using {sum(r['calls'] for r in controls)} charged solves. Lower is better.","","|Frozen policy|A fine compliance|B fine compliance|A vs initial|B vs initial|","|---|---:|---:|---:|---:|"]
cases={"A":Problem("cantilever_3d",(12,6,3),young=82000,force=12,fraction=.72),
       "B":Problem("multi_load",(11,4,5),young=62000,force=9,fraction=.77)}
for name,source in sources.items():
    scores=[]
    for k,p in cases.items():
        vals=[trial(f"blind-{name}-{k}-{s}",p,s,source,25,True)["fine"] for s in (53,83)]
        scores.append(mean(vals) if all(v is not None for v in vals) else float("nan"))
    if name=="initial":
        refs=scores
    a,b=scores
    lines.append(f"|{name}|{a:.6g}|{b:.6g}|{100*(a/refs[0]-1):+.2f}%|{100*(b/refs[1]-1):+.2f}%|")
(study/"README.md").write_text("\n".join(lines)+"\n")
