"""Phase 8 study: strong non-LLM controls, independent scikit-fem cross-solver
verification, out-of-family holed geometry, runtime profiling, and matched
wall-clock budget comparison.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from toporesearch.baselines import (
    EXPERT_BESO_SOURCE,
    PARAMETRIC_SEARCH_SOURCE,
    GeneralSIMP,
    expert_beso_propose,
    optimize_general_simp,
    parametric_search_propose,
)
from toporesearch.cross_solver import solve_skfem_p1, solve_skfem_q1
from toporesearch.engine import episode, fingerprints, save, strategy_source
from toporesearch.fem import evaluate
from toporesearch.problems import CASES, Problem

ROOT = Path(__file__).resolve().parents[2]
PHASE6_SRC = (ROOT / "results" / "phase6-load-aware" / "run1" / "accepted.py").read_text()
OUT_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class HoledCantilever(Problem):
    """Out-of-family cantilever domain with a central through-hole."""

    def domain(self):
        d = np.ones(self.shape, dtype=bool)
        d[3:8, 2:4, :] = False
        return d


def build_cases():
    return {
        "rectangle_z": Problem("cantilever_3d", (11, 5, 4), load_axes=(2,)),
        "rectangle_yz": Problem("cantilever_3d", (11, 5, 4), load_axes=(1, 2)),
        "bracket_z": Problem("bracket_3d", (10, 6, 3), load_axes=(2,)),
        "bracket_yz": Problem("bracket_3d", (10, 6, 3), load_axes=(1, 2)),
        "holed_cantilever_z": HoledCantilever(
            "holed_cantilever_3d", (11, 6, 3), fraction=0.75, load_axes=(2,)
        ),
    }


def load_phase6_callable():
    ns = {}
    exec(compile(PHASE6_SRC, "phase6_accepted.py", "exec"), ns)
    return ns["propose_design"]


def run_inprocess_budget(problem, propose_fn, *, fem_budget=None, time_budget=None, seed=53):
    """Run a propose_design strategy in-process to separate solver/algorithm time
    from worker.py subprocess spawn overhead, or to run a matched wall-clock budget.
    """
    domain = problem.domain()
    pads = problem.pads()
    target = int(domain.sum() * problem.fraction)
    pdict = asdict(problem)
    best = None
    best_mask = None
    fem_calls = 0
    proposals = 0
    propose_seconds = 0.0
    fem_seconds = 0.0
    start = time.monotonic()
    max_proposals = (4 * fem_budget) if fem_budget is not None else 10000
    for step in range(max_proposals):
        if fem_budget is not None and fem_calls >= fem_budget:
            break
        if time_budget is not None and (time.monotonic() - start) >= time_budget:
            break
        req = dict(
            step=step,
            seed=seed,
            domain=domain.tolist(),
            pads=pads.tolist(),
            target=target,
            problem=pdict,
            best=best,
        )
        t0 = time.monotonic()
        resp = propose_fn(req)
        propose_seconds += time.monotonic() - t0
        proposals += 1
        mask = np.asarray(resp["mask"], dtype=bool)
        if mask.sum() > target:
            continue
        t1 = time.monotonic()
        try:
            metrics, fields = evaluate(problem, mask, refinement=1)
        except ValueError:
            fem_seconds += time.monotonic() - t1
            continue
        fem_seconds += time.monotonic() - t1
        fem_calls += 1
        if metrics["feasible"] and (
            best is None or metrics["compliance"] < best["score"] - 1e-12
        ):
            best = dict(
                score=float(metrics["compliance"]),
                mask=mask.tolist(),
                energy=fields["cell_energy"].tolist(),
                params=resp.get("params"),
            )
            best_mask = mask.copy()
    total = time.monotonic() - start
    return dict(
        mask=best_mask,
        compliance=best["score"] if best is not None else None,
        fem_calls=fem_calls,
        proposals=proposals,
        total_seconds=total,
        propose_seconds=propose_seconds,
        fem_seconds=fem_seconds,
    )


def run_simp_time_budget(problem, time_budget):
    """Run GeneralSIMP under a wall-clock budget."""
    start = time.monotonic()
    solver = GeneralSIMP(problem)
    x = solver.initial()
    best_comp = None
    best_mask = None
    fem_calls = 0
    iters = 0
    while (time.monotonic() - start) < time_budget and iters < 200:
        _, dc, density, _ = solver.solve(x)
        fem_calls += 1
        mask = solver.project(density)
        metrics, _ = evaluate(problem, mask, refinement=1)
        fem_calls += 1
        iters += 1
        if metrics["feasible"] and (best_comp is None or metrics["compliance"] < best_comp):
            best_comp = float(metrics["compliance"])
            best_mask = mask.copy()
        x = solver.update(x, dc)
    return dict(
        mask=best_mask,
        compliance=best_comp,
        fem_calls=fem_calls,
        iterations=iters,
        total_seconds=time.monotonic() - start,
    )


def audit_mask_all_solvers(problem, mask):
    """Audit a frozen binary mask with internal fem.py P1, skfem P1, and skfem Q1."""
    mask_sha = hashlib.sha256(np.asarray(mask, dtype=bool).tobytes()).hexdigest()
    internal_r2, _ = evaluate(problem, mask, refinement=2)
    skfem_p1_r2 = solve_skfem_p1(problem, mask, refinement=2)
    skfem_q1_r2 = solve_skfem_q1(problem, mask, refinement=2)
    p1_rel_err = abs(skfem_p1_r2["compliance"] - internal_r2["compliance"]) / internal_r2["compliance"]
    return dict(
        winner_mask_sha256=mask_sha,
        winner_cells=int(np.asarray(mask, dtype=bool).sum()),
        internal_p1_r2=float(internal_r2["compliance"]),
        skfem_p1_r2=float(skfem_p1_r2["compliance"]),
        skfem_p1_rel_err=float(p1_rel_err),
        skfem_q1_r2=float(skfem_q1_r2["compliance"]),
    )


def main(reuse=False):
    cases = build_cases()
    sources = {
        "phase6": PHASE6_SRC,
        "expert_beso": EXPERT_BESO_SOURCE,
        "parametric_search": PARAMETRIC_SEARCH_SOURCE,
        "hybrid": strategy_source("hybrid"),
    }
    budget = 24
    seed = 53
    work_dir = ROOT / "runs" / "phase8-controls"
    if not reuse:
        if work_dir.exists():
            import shutil
            shutil.rmtree(work_dir)
        work_dir.mkdir(parents=True)
    else:
        work_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    print("=== 1. Matched 24-FEM-call Control & Cross-Solver Study ===", flush=True)
    for case_name, problem in cases.items():
        # Subprocess-isolated strategies via episode()
        for method, src in sources.items():
            ep_dir = work_dir / f"{case_name}_{method}"
            if reuse and (ep_dir / "best.npz").is_file() and (ep_dir / "trace.json").is_file():
                trace = json.loads((ep_dir / "trace.json").read_text())
                elapsed = float(sum(r.get("seconds", 0.0) for r in trace))
            else:
                t0 = time.monotonic()
                _, trace = episode(
                    problem, seed, 4 * budget, src, ep_dir, t0 + 240, fem_limit=budget, refinement=1
                )
                elapsed = time.monotonic() - t0
            calls = sum(r["fem_calls"] for r in trace)
            with np.load(ep_dir / "best.npz", allow_pickle=False) as arc:
                mask = arc["mask"]
            best_row = json.loads((ep_dir / "best.json").read_text())
            audit = audit_mask_all_solvers(problem, mask)
            row = dict(
                case=case_name,
                strategy=method,
                fem_calls=calls,
                proposals=len(trace),
                search_compliance_r1=float(best_row["compliance"]),
                runtime_seconds=elapsed,
                **audit,
            )
            rows.append(row)
            print(
                f"{case_name:20s} {method:18s} calls={calls:2d} "
                f"P1_r2={audit['internal_p1_r2']:.6f} (skfem_err={audit['skfem_p1_rel_err']:.2e}) "
                f"Q1_r2={audit['skfem_q1_r2']:.6f} t={elapsed:.2f}s",
                flush=True,
            )

        # GeneralSIMP (supports both rectangular and non-rectangular/holed domains)
        ep_dir = work_dir / f"{case_name}_general_simp"
        if reuse and (ep_dir / "best.npz").is_file() and (ep_dir / "summary.json").is_file():
            res = json.loads((ep_dir / "summary.json").read_text())
            trace = json.loads((ep_dir / "trace.json").read_text())
            elapsed = float(sum(r.get("seconds", 0.0) for r in trace))
        else:
            t0 = time.monotonic()
            res = optimize_general_simp(problem, ep_dir, budget // 2)
            elapsed = time.monotonic() - t0
        with np.load(ep_dir / "best.npz", allow_pickle=False) as arc:
            mask = arc["mask"]
        audit = audit_mask_all_solvers(problem, mask)
        row = dict(
            case=case_name,
            strategy="general_simp",
            fem_calls=int(res["total_fem_calls"]),
            proposals=budget // 2,
            search_compliance_r1=float(res["best"]["compliance"]),
            runtime_seconds=elapsed,
            **audit,
        )
        rows.append(row)
        print(
            f"{case_name:20s} {'general_simp':18s} calls={res['total_fem_calls']:2d} "
            f"P1_r2={audit['internal_p1_r2']:.6f} (skfem_err={audit['skfem_p1_rel_err']:.2e}) "
            f"Q1_r2={audit['skfem_q1_r2']:.6f} t={elapsed:.2f}s",
            flush=True,
        )

    print("\n=== 2. Runtime Profiling Breakdown (rectangle_z, 24 FEM calls) ===", flush=True)
    rect_z = cases["rectangle_z"]
    phase6_fn = load_phase6_callable()
    profiling = {}
    for name, fn in (
        ("phase6", phase6_fn),
        ("expert_beso", expert_beso_propose),
        ("parametric_search", parametric_search_propose),
    ):
        inproc = run_inprocess_budget(rect_z, fn, fem_budget=24, seed=seed)
        sub_row = next(r for r in rows if r["case"] == "rectangle_z" and r["strategy"] == name)
        spawn_overhead = max(0.0, sub_row["runtime_seconds"] - inproc["total_seconds"])
        profiling[name] = dict(
            subprocess_total_s=sub_row["runtime_seconds"],
            inprocess_total_s=inproc["total_seconds"],
            subprocess_spawn_overhead_s=spawn_overhead,
            propose_python_s=inproc["propose_seconds"],
            fem_solve_s=inproc["fem_seconds"],
            fem_calls=inproc["fem_calls"],
        )
        print(
            f"{name:18s} sub={sub_row['runtime_seconds']:.2f}s "
            f"inproc={inproc['total_seconds']:.2f}s (spawn={spawn_overhead:.2f}s, "
            f"propose={inproc['propose_seconds']:.2f}s, fem={inproc['fem_seconds']:.2f}s)",
            flush=True,
        )
    simp_row = next(r for r in rows if r["case"] == "rectangle_z" and r["strategy"] == "general_simp")
    profiling["general_simp"] = dict(
        inprocess_total_s=simp_row["runtime_seconds"],
        fem_calls=simp_row["fem_calls"],
    )
    print(f"{'general_simp':18s} inproc={simp_row['runtime_seconds']:.2f}s", flush=True)

    print("\n=== 3. Matched Wall-Clock Budget (5.0s in-process, rectangle_z & bracket_z) ===", flush=True)
    wall_budget_s = 5.0
    wall_results = []
    for case_name in ("rectangle_z", "bracket_z"):
        problem = cases[case_name]
        for name, fn in (("phase6", phase6_fn), ("expert_beso", expert_beso_propose)):
            res = run_inprocess_budget(problem, fn, time_budget=wall_budget_s, seed=seed)
            audit = audit_mask_all_solvers(problem, res["mask"])
            entry = dict(
                case=case_name,
                strategy=name,
                wall_budget_s=wall_budget_s,
                actual_seconds=res["total_seconds"],
                fem_calls=res["fem_calls"],
                **audit,
            )
            wall_results.append(entry)
            print(
                f"{case_name:14s} {name:14s} calls={res['fem_calls']:3d} "
                f"P1_r2={audit['internal_p1_r2']:.6f} Q1_r2={audit['skfem_q1_r2']:.6f}",
                flush=True,
            )
        sres = run_simp_time_budget(problem, wall_budget_s)
        audit = audit_mask_all_solvers(problem, sres["mask"])
        entry = dict(
            case=case_name,
            strategy="general_simp",
            wall_budget_s=wall_budget_s,
            actual_seconds=sres["total_seconds"],
            fem_calls=sres["fem_calls"],
            **audit,
        )
        wall_results.append(entry)
        print(
            f"{case_name:14s} {'general_simp':14s} calls={sres['fem_calls']:3d} "
            f"P1_r2={audit['internal_p1_r2']:.6f} Q1_r2={audit['skfem_q1_r2']:.6f}",
            flush=True,
        )

    max_skfem_err = max(r["skfem_p1_rel_err"] for r in rows)
    summary = dict(
        protected_sha256=fingerprints(),
        max_skfem_p1_relative_error=max_skfem_err,
        matched_fem_budget=budget,
        episodes=rows,
        profiling_rectangle_z=profiling,
        matched_wall_clock=wall_results,
    )
    save(OUT_DIR / "summary.json", summary)
    print(f"\nSaved summary to {OUT_DIR / 'summary.json'} (max skfem P1 rel err: {max_skfem_err:.2e})")


if __name__ == "__main__":
    import sys
    main(reuse="--reuse" in sys.argv[1:])
