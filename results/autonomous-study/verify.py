"""Verify retained evidence, source lineage, search accounting and fine meshes."""
import hashlib
import json

import numpy as np

from automodsim.fem import evaluate
from automodsim.problems import validate
from dataclasses import replace
from study import CASES_TO_TEST, STUDY


def load(path):
    return json.loads(path.read_text())


history = load(STUDY / "history.json")
assert len(history) == 21
parent = None
for i, row in enumerate(history):
    assert row["id"] == f"exp_{i:03d}" and row["parent"] == parent
    assert row["strategy"] == ("external" if i else "random")
    directory = STUDY / "revisions" / row["id"]
    assert hashlib.sha256((directory / "design.py").read_bytes()).hexdigest() == row["source_sha256"]
    if row["decision"] == "keep":
        parent = row["id"]
assert parent == load(STUDY / "summary.json")["winner"]
assert (STUDY / "accepted.py").read_bytes() == (STUDY / "revisions" / parent / "design.py").read_bytes()
count = 0
for case, problem in CASES_TO_TEST.items():
    for cap in ((10,25,50,100) if case == "development" else (25,)):
        for method in ("initial","winner","simp"):
            seeds = [None] if method == "simp" else ([11,29] if case == "development" else [43,71])
            for seed in seeds:
                key = f"{case}-{cap}-{method}-{seed}"
                row = load(STUDY / f"{key}.json")
                directory = STUDY / "validation" / key
                trace = load(directory / "trace.json")
                assert len(trace) == row["attempts"]
                if method == "simp":
                    calls = sum(r["soft_fem_calls"] + r["binary_fem_calls"] for r in trace)
                    scores = [r["binary_compliance"] for r in trace]
                else:
                    source = (STUDY / "accepted.py" if method == "winner" else STUDY / "revisions/exp_000/design.py")
                    assert hashlib.sha256(source.read_bytes()).hexdigest() == row["source_sha256"]
                    calls = sum(r["fem_calls"] for r in trace)
                    scores = [r["compliance"] for r in trace if r["feasible"]]
                assert calls == row["calls"] <= cap and len(scores) == row["feasible"]
                if scores:
                    assert np.isclose(min(scores),row["compliance"],rtol=1e-8,atol=1e-12)
                    with np.load(directory / "mask.npz") as archive:
                        mask = validate(problem,archive["mask"])
                    for level, field in [(1,"compliance"),(2,"fine_compliance")]:
                        refined = mask
                        for axis in range(3):
                            refined = np.repeat(refined,level,axis)
                        p = replace(problem, shape=refined.shape, spacing=problem.spacing/level)
                        metrics, _ = evaluate(p,refined)
                        assert metrics["feasible"] and np.isclose(metrics["compliance"],row[field],rtol=1e-8,atol=1e-12)
                else:
                    assert row["compliance"] is None and row["fine_compliance"] is None
                count += 1
print(f"Verified {len(history)-1} autonomous round records and {count} validation episodes.")
