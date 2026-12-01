"""Audit the recorded trajectories, comparison traces and held-out meshes."""
import hashlib
import json
from pathlib import Path

import numpy as np
from automodsim.fem import evaluate
from automodsim.problems import Problem
from dataclasses import replace

study = Path(__file__).resolve().parent
raw = Path("runs/phase3-replication")


def read(path):
    return json.loads(path.read_text())


for i in range(1,4):
    dest = study/f"run{i}"
    h = read(dest/"history.json")
    assert len(h) == 21
    parent = None
    for j,r in enumerate(h):
        assert r["id"] == f"exp_{j:03d}" and r["parent"] == parent
        assert r["strategy"] == ("external" if j else "random")
        assert hashlib.sha256((dest/r["id"]/"design.py").read_bytes()).hexdigest() == r["source_sha256"]
        if r["decision"] == "keep":
            parent = r["id"]
    assert parent == read(dest/"summary.json")["winner"]
    assert (dest/"accepted.py").read_bytes() == (dest/parent/"design.py").read_bytes()
    assert sum(r["fem_calls"] for r in h) == read(dest/"summary.json")["fem_calls"] <= 420
controls = sorted(study.glob("control-*.json"))
blind = sorted(study.glob("blind-*.json"))
assert len(controls)==4 and len(blind)==20
for path in controls + blind:
    row = read(path)
    work = raw/path.stem
    trace = read(work/"trace.json")
    assert row["attempts"]==len(trace)
    assert row["calls"]==sum(r["fem_calls"] for r in trace)<=row["cap"]
    good = [r["compliance"] for r in trace if r["feasible"]]
    assert len(good)==row["feasible"]
    if not good:
        assert row["coarse"] is None and row["fine"] is None
        continue
    assert np.isclose(min(good),row["coarse"])
    if path in blind:
        _,method,case,_ = path.stem.split("-")
        prior = Path("results/autonomous-study")
        source = (prior/"revisions/exp_000/design.py" if method=="initial" else prior/"accepted.py" if method=="prior" else study/method/"accepted.py")
        assert hashlib.sha256(source.read_bytes()).hexdigest() == row["sha256"]
        p = Problem("cantilever_3d",(12,6,3),young=82000,force=12,fraction=.72) if case=="A" else Problem("multi_load",(11,4,5),young=62000,force=9,fraction=.77)
        with np.load(work/"best.npz") as archive:
            mask=archive["mask"]
        for axis in range(3):
            mask=np.repeat(mask,2,axis)
        metrics,_=evaluate(replace(p,shape=mask.shape,spacing=p.spacing/2),mask)
        assert metrics["feasible"] and np.isclose(metrics["compliance"],row["fine"],rtol=1e-8,atol=1e-12)
print("Audited three trajectories, four controls and twenty blind episodes.")
