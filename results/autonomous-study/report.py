"""Generate the study report and plot after all expected runs finish."""
import json
import shutil
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt

from study import ROOT, STUDY


def load(path):
    return json.loads(path.read_text())


evidence = ROOT / "evidence"
history = load(evidence / "history.json")
assert len(history) == 21
rows = [load(p) for p in STUDY.glob("*-*.json")]
assert len(rows) == 30
groups = {}
for r in rows:
    groups.setdefault((r["case"],r["cap"],r["method"]), []).append(r)
winner = load(evidence / "summary.json")["winner"]
base = history[0]["score"]
score = next(r["score"] for r in history if r["id"] == winner)
kept = sum(r["decision"] == "keep" for r in history[1:])
report = [
    "# Autonomous engineering algorithm research",
    "",
    f"The controller ran 20 external editor opportunities. It kept {kept} revisions. "
    f"The accepted development score changed from {base:.6f} to {score:.6f} "
    f"({100*(1-score/base):.2f}% decrease). The final accepted source was {winner}.",
    "",
    "The table reports mean best binary compliance across assigned seeds. SIMP is deterministic. "
    "Search time excludes fine-mesh evaluation. The feasibility denominator includes rejected proposals.",
    "",
    "|Case|FEM ceiling|Method|Mean calls|Feasible / proposals|Mean seconds|Coarse compliance|Fine compliance|",
    "|---|---:|---|---:|---:|---:|---:|---:|",
]
for (case,cap,method), group in sorted(groups.items()):
    def avg(field):
        return mean(r[field] for r in group)
    report.append(f"|{case}|{cap}|{method}|{avg('calls'):.1f}|"
                  f"{sum(r['feasible'] for r in group)}/{sum(r['attempts'] for r in group)}|"
                  f"{avg('seconds'):.2f}|{avg('compliance'):.6g}|{avg('fine_compliance'):.6g}|")
report += ["", "## Budget dependence", ""]
for cap in (10,25,50,100):
    def dev_mean(method):
        return mean(r["fine_compliance"] for r in groups["development",cap,method])
    report.append(f"- At {cap} allowed solves, the frozen policy's mean fine compliance differed by "
                  f"{100*(dev_mean('winner')/dev_mean('initial')-1):+.2f}% from the original heuristic and "
                  f"{100*(dev_mean('winner')/dev_mean('simp')-1):+.2f}% from SIMP.")
report += ["","![Development budget comparison](budget.png)","","## Revision decisions","",
           "The first two edits targeted disconnected proposals and both were discarded. "
           "Revision 3 used shared-face stiffness and batched energy-guided swaps, and the controller "
           "retained it. Revision 6 targeted lateral balance in 3D. Revision 9 improved the ranking "
           "of complete 2D material exchanges. Revisions 10 through 14 tried several 3D updates from "
           "the same accepted parent without beating its score. These archived decisions show a switch "
           "in research direction and retention of the stronger parent after unsuccessful changes.","",
           "|Revision|Parent|Decision|Score|FEM calls|","|---|---|---|---:|---:|"]
for row in history:
    report.append(f"|{row['id']}|{row['parent']}|{row['decision']}|{row['score']}|{row['fem_calls']}|")
report += ["", "## Independent tests", ""]
for case in ("slender","biaxial"):
    for comparator in ("initial","simp"):
        def fine(method):
            return mean(r["fine_compliance"] for r in groups[case,25,method])
        report.append(f"- On {case}, the frozen policy's mean fine-mesh compliance was "
                      f"{100*(fine('winner')/fine(comparator)-1):+.2f}% relative to {comparator}.")
report += ["","Two fixed transfer domains and two stochastic seeds per domain support only a bounded "
           "test of transfer. The refined evaluation reuses the same physical model. One autonomous "
           "trajectory cannot measure between-run reliability or demonstrate general algorithm superiority.",
           "", "## Reproduction", "", "Use the controller parameters in config.json, the experiment instructions "
           "in protocol.md and the archived revision sources. After completing the controller run, invoke "
           "`PYTHONPATH=. python results/autonomous-study/study.py METHOD` for initial, simp and winner. "
           "Live agent output and execution times can vary."]
for method in ("initial","simp","winner"):
    budgets = [10,25,50,100]
    plt.plot(budgets,[mean(r["fine_compliance"] for r in groups["development",b,method]) for b in budgets], "o-", label=method)
plt.xlabel("Search FEM ceiling")
plt.ylabel("Fine-mesh compliance (N mm)")
plt.legend()
plt.tight_layout()
plt.savefig(STUDY / "budget.png", dpi=160)
(STUDY / "README.md").write_text("\n".join(report)+"\n")
for name in ("config.json","history.json","summary.json","accepted.py","program.md"):
    shutil.copy(evidence / name, STUDY / name)
for exp in sorted(evidence.glob("exp_*")):
    dest = STUDY / "revisions" / exp.name
    dest.mkdir(parents=True,exist_ok=True)
    for name in ("design.py","hypothesis.md","metrics.json"):
        if (exp / name).exists():
            shutil.copy(exp / name,dest / name)
    for trace in exp.glob("*/trace.json"):
        case_dir = dest / trace.parent.name
        case_dir.mkdir(exist_ok=True)
        shutil.copy(trace, case_dir / "trace.json")
# Keep compact numerical evidence for independent verification of each table row.
for r in rows:
    key = f"{r['case']}-{r['cap']}-{r['method']}-{r['seed']}"
    work = ROOT / "validation" / key
    dest = STUDY / "validation" / key
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy(work / "run/trace.json", dest / "trace.json")
    if r["compliance"] is not None:
        import numpy as np
        with np.load(work / "run/best.npz") as best:
            np.savez_compressed(dest / "mask.npz", mask=best["mask"])
        shutil.copy(work / "audit/summary.json", dest / "fine.json")
