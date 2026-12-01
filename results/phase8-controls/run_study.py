"""Phase 8 study: strong non-LLM controls, independent scikit-fem cross-solver
verification, out-of-family holed geometry, provenance-checked runtime profiling,
and matched wall-clock budget comparison.
"""

import argparse
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import shutil
import time

import numpy as np

from toporesearch.baselines import (
    PARAMETRIC_SEARCH_SOURCE,
    REFERENCE_BESO_SOURCE,
    GeneralSIMP,
    optimize_general_simp,
    parametric_search_propose,
    reference_beso_propose,
)
from toporesearch.comparison import manifest_digest
from toporesearch.cross_solver import solve_skfem_p1, solve_skfem_q1
from toporesearch.engine import episode, save, strategy_source
from toporesearch.fem import evaluate
from toporesearch.manifest import (
    allocate_run_dir,
    episode_fingerprint,
    runtime_environment,
    sha256_bytes,
    sha256_text,
    study_fingerprints,
    verify_reusable_episode,
    write_episode_manifest,
)
from toporesearch.problems import HoledCantileverProblem, Problem, serialize_problem

ROOT = Path(__file__).resolve().parents[2]
PHASE6_SRC = (ROOT / "results" / "phase6-load-aware" / "run1" / "accepted.py").read_text()
OUT_DIR = Path(__file__).resolve().parent


def build_cases():
    return {
        "rectangle_z": Problem("cantilever_3d", (11, 5, 4), load_axes=(2,)),
        "rectangle_yz": Problem("cantilever_3d", (11, 5, 4), load_axes=(1, 2)),
        "bracket_z": Problem("bracket_3d", (10, 6, 3), load_axes=(2,)),
        "bracket_yz": Problem("bracket_3d", (10, 6, 3), load_axes=(1, 2)),
        "holed_cantilever_z": HoledCantileverProblem(
            "holed_cantilever_3d", (11, 6, 3), fraction=0.75, load_axes=(2,)
        ),
    }


def load_phase6_callable():
    ns = {}
    exec(compile(PHASE6_SRC, "phase6_accepted.py", "exec"), ns)
    return ns["propose_design"]


def run_inprocess_budget(problem, propose_fn, *, fem_budget=None, time_budget=None, seed=53):
    """Run a propose_design strategy in-process for profiling or matched wall-clock study."""
    if fem_budget is None and time_budget is None:
        raise ValueError("specify fem_budget or time_budget")
    domain = problem.domain()
    pads = problem.pads()
    target = int(domain.sum() * problem.fraction)
    pdict = {**asdict(problem), "bc_type": problem.bc_type}
    best = None
    best_mask = None
    fem_calls = 0
    proposals = 0
    propose_seconds = 0.0
    fem_seconds = 0.0
    last_improvement_fem_call = 0
    start = time.monotonic()
    max_proposals = (4 * fem_budget) if fem_budget is not None else None
    step_iter = range(max_proposals) if max_proposals is not None else itertools.count()
    termination_reason = "proposal_cap"
    for step in step_iter:
        if fem_budget is not None and fem_calls >= fem_budget:
            termination_reason = "fem_budget"
            break
        if time_budget is not None and (time.monotonic() - start) >= time_budget:
            termination_reason = "wall_clock_budget"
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
            last_improvement_fem_call = fem_calls
    total = time.monotonic() - start
    return dict(
        mask=best_mask,
        compliance=best["score"] if best is not None else None,
        fem_calls=fem_calls,
        proposals=proposals,
        total_seconds=total,
        propose_seconds=propose_seconds,
        fem_seconds=fem_seconds,
        last_improvement_fem_call=last_improvement_fem_call,
        termination_reason=termination_reason,
    )


def run_simp_time_budget(problem, time_budget, *, max_iters=None, convergence_tol=1e-4):
    """Run GeneralSIMP under a wall-clock budget without arbitrary early iteration caps."""
    start = time.monotonic()
    solver = GeneralSIMP(problem)
    x = solver.initial()
    best_comp = None
    best_mask = None
    fem_calls = 0
    iters = 0
    final_max_dx = None
    first_converged_iter = None
    last_improvement_fem_call = 0
    while (time.monotonic() - start) < time_budget and (max_iters is None or iters < max_iters):
        _, dc, density, _ = solver.solve(x)
        fem_calls += 1
        mask = solver.project(density)
        metrics, _ = evaluate(problem, mask, refinement=1)
        fem_calls += 1
        iters += 1
        if metrics["feasible"] and (best_comp is None or metrics["compliance"] < best_comp):
            best_comp = float(metrics["compliance"])
            best_mask = mask.copy()
            last_improvement_fem_call = fem_calls
        x_next = solver.update(x, dc)
        final_max_dx = float(np.max(np.abs(x_next - x)))
        if final_max_dx < convergence_tol and first_converged_iter is None:
            first_converged_iter = iters
        x = x_next
    total_seconds = time.monotonic() - start
    termination_reason = (
        "max_iterations"
        if (max_iters is not None and iters >= max_iters and total_seconds < time_budget)
        else "wall_clock_budget"
    )
    return dict(
        mask=best_mask,
        compliance=best_comp,
        fem_calls=fem_calls,
        iterations=iters,
        total_seconds=total_seconds,
        final_max_dx=final_max_dx,
        converged=bool(final_max_dx is not None and final_max_dx < convergence_tol),
        first_converged_iter=first_converged_iter,
        last_improvement_fem_call=last_improvement_fem_call,
        termination_reason=termination_reason,
    )


def audit_mask_all_solvers(problem, mask):
    """Audit a frozen binary mask with internal fem.py P1, skfem P1, and skfem Q1."""
    mask_sha = sha256_bytes(np.asarray(mask, dtype=bool).tobytes())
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


def _finite_number(val, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"non-numeric timing field {name}: {val!r}")
    out = float(val)
    if not np.isfinite(out):
        raise ValueError(f"non-finite timing field {name}: {val!r}")
    return out


def verify_summary_consistency(summary: dict) -> None:
    """Ensure every profiling and timing field derives directly from archived episodes."""
    episodes = summary.get("episodes", [])
    if not episodes:
        raise ValueError("summary contains no episodes")
    for row in episodes:
        rt = _finite_number(row.get("runtime_seconds"), "runtime_seconds")
        w_s = _finite_number(row.get("worker_seconds_sum"), "worker_seconds_sum")
        f_s = _finite_number(row.get("fem_seconds_sum"), "fem_seconds_sum")
        c_s = _finite_number(row.get("controller_io_seconds"), "controller_io_seconds")
        if rt <= 0.0:
            raise ValueError(f"invalid runtime_seconds for {row.get('case')}/{row.get('strategy')}: {rt}")
        if any(v < 0.0 for v in (w_s, f_s, c_s)):
            raise ValueError(f"negative timing component for {row.get('case')}/{row.get('strategy')}")
        if abs((w_s + f_s + c_s) - rt) > 1e-6:
            raise ValueError(f"timing components do not sum to runtime_seconds for {row.get('case')}/{row.get('strategy')}")
    profiling = summary.get("profiling_rectangle_z", {})
    for strat, prof in profiling.items():
        sub_row = next(
            (r for r in episodes if r["case"] == "rectangle_z" and r["strategy"] == strat),
            None,
        )
        if sub_row is None:
            raise ValueError(f"profiling strategy {strat} missing from rectangle_z episodes")
        inproc_total = _finite_number(prof.get("inprocess_total_s"), f"{strat}.inprocess_total_s")
        if inproc_total <= 0.0:
            raise ValueError(f"{strat} inprocess_total_s must be positive finite")
        if strat == "general_simp":
            if inproc_total != sub_row["runtime_seconds"]:
                raise ValueError("general_simp profiling mismatch against episode runtime_seconds")
        else:
            sub_total = _finite_number(prof.get("subprocess_total_s"), f"{strat}.subprocess_total_s")
            sub_worker = _finite_number(prof.get("subprocess_worker_s"), f"{strat}.subprocess_worker_s")
            sub_fem = _finite_number(prof.get("subprocess_fem_s"), f"{strat}.subprocess_fem_s")
            sub_ctrl = _finite_number(prof.get("subprocess_controller_io_s"), f"{strat}.subprocess_controller_io_s")
            inproc_propose = _finite_number(prof.get("inprocess_propose_python_s"), f"{strat}.inprocess_propose_python_s")
            inproc_fem = _finite_number(prof.get("inprocess_fem_solve_s"), f"{strat}.inprocess_fem_solve_s")
            overhead = _finite_number(prof.get("process_and_controller_overhead_s"), f"{strat}.process_and_controller_overhead_s")

            if sub_total != sub_row["runtime_seconds"]:
                raise ValueError(f"{strat} subprocess_total_s != episode runtime_seconds")
            if sub_worker != sub_row["worker_seconds_sum"]:
                raise ValueError(f"{strat} subprocess_worker_s != episode worker_seconds_sum")
            if sub_fem != sub_row["fem_seconds_sum"]:
                raise ValueError(f"{strat} subprocess_fem_s != episode fem_seconds_sum")
            if sub_ctrl != sub_row["controller_io_seconds"]:
                raise ValueError(f"{strat} subprocess_controller_io_s != episode controller_io_seconds")
            if inproc_fem <= 0.0 or inproc_propose < 0.0 or overhead < 0.0:
                raise ValueError(f"{strat} invalid in-process or overhead timing")
            if inproc_fem > inproc_total or inproc_propose > inproc_total:
                raise ValueError(f"{strat} in-process component exceeds inprocess_total_s")
            if inproc_propose + inproc_fem > inproc_total + 1e-12 * max(1.0, inproc_total):
                raise ValueError(f"{strat} sum of in-process components exceeds inprocess_total_s")
            expected_overhead = max(0.0, sub_total - inproc_total)
            if abs(overhead - expected_overhead) > 1e-12:
                raise ValueError(f"{strat} overhead does not reconcile with subprocess - inprocess")
    for row in summary.get("matched_wall_clock", []):
        if not row.get("termination_reason"):
            raise ValueError(f"missing termination_reason on wall-clock row {row}")


def _copy_verified_episode(src_dir: Path, dst_dir: Path, expected_sha: str, expected_budget: int):
    manifest = verify_reusable_episode(src_dir, expected_sha, expected_budget=expected_budget)
    shutil.copytree(src_dir, dst_dir)
    return manifest


def run_study(*, out_dir: Path = None, reuse_from: Path = None, publish: bool = False):
    cases = build_cases()
    sources = {
        "phase6": PHASE6_SRC,
        "reference_beso": REFERENCE_BESO_SOURCE,
        "parametric_search": PARAMETRIC_SEARCH_SOURCE,
        "hybrid": strategy_source("hybrid"),
    }
    budget = 24
    proposal_cap = 4 * budget
    seed = 53
    refinement = 1
    audit_refinement = 2
    wall_budget_s = 5.0

    eval_hashes = study_fingerprints(extra_files=(Path(__file__),))
    strategy_hashes = {
        **{name: sha256_text(src) for name, src in sources.items()},
        "general_simp": sha256_bytes((ROOT / "toporesearch" / "baselines.py").read_bytes()),
    }
    cases_serialized = {name: serialize_problem(prob) for name, prob in cases.items()}

    if out_dir is None:
        run_dir = allocate_run_dir(ROOT / "runs" / "phase8-controls")
    else:
        run_dir = Path(out_dir)
        run_dir.mkdir(parents=True, exist_ok=False)

    src_dir = run_dir / "sources"
    src_dir.mkdir()
    for name, src in sources.items():
        (src_dir / f"{name}.py").write_text(src)

    episodes_root = run_dir / "episodes"
    episodes_root.mkdir()
    config_body = dict(
        schema_version=2,
        run_id=run_dir.name,
        matched_fem_budget=budget,
        proposal_cap=proposal_cap,
        seed=seed,
        search_refinement=refinement,
        audit_refinement=audit_refinement,
        wall_budget_s=wall_budget_s,
        cases=cases_serialized,
        evaluator_sha256=eval_hashes,
        strategy_sha256=strategy_hashes,
        runtime=runtime_environment(),
        reused_from=str(reuse_from) if reuse_from is not None else None,
    )
    config = dict(config_body, manifest_sha256=manifest_digest(config_body))
    save(run_dir / "config.json", config)
    save(run_dir / "status.json", dict(status="running", manifest_sha256=config["manifest_sha256"]))

    reuse_root = (Path(reuse_from) / "episodes") if reuse_from is not None else None

    rows = []
    print(f"Run directory: {run_dir}", flush=True)
    print("=== 1. Matched 24-FEM-call Control & Cross-Solver Study ===", flush=True)
    for case_name, problem in cases.items():
        case_def = cases_serialized[case_name]
        for method, src in sources.items():
            ep_dir = episodes_root / f"{case_name}_{method}"
            ep_sha = episode_fingerprint(
                case_def=case_def,
                strategy_name=method,
                strategy_sha256=strategy_hashes[method],
                seed=seed,
                budget=budget,
                proposal_cap=proposal_cap,
                refinement=refinement,
                evaluator_sha256=eval_hashes,
            )
            reused_manifest = None
            if reuse_root is not None and (reuse_root / f"{case_name}_{method}").is_dir():
                try:
                    reused_manifest = _copy_verified_episode(
                        reuse_root / f"{case_name}_{method}", ep_dir, ep_sha, budget
                    )
                except ValueError as exc:
                    print(f"[cache-miss {case_name}_{method}] {exc}", flush=True)
            if reused_manifest is not None:
                manifest = reused_manifest
                trace = json.loads((ep_dir / "trace.json").read_text())
                with np.load(ep_dir / "best.npz", allow_pickle=False) as arc:
                    mask = arc["mask"]
                best_row = json.loads((ep_dir / "best.json").read_text())
            else:
                t0 = time.monotonic()
                _, trace = episode(
                    problem, seed, proposal_cap, src, ep_dir, t0 + 240,
                    fem_limit=budget, refinement=refinement,
                )
                elapsed = time.monotonic() - t0
                calls = sum(r["fem_calls"] for r in trace)
                worker_sum = float(sum(r.get("worker_seconds", 0.0) for r in trace))
                fem_sum = float(sum(r.get("fem_seconds", 0.0) for r in trace))
                ctrl_io = max(0.0, elapsed - worker_sum - fem_sum)
                with np.load(ep_dir / "best.npz", allow_pickle=False) as arc:
                    mask = arc["mask"]
                best_row = json.loads((ep_dir / "best.json").read_text())
                mask_sha = sha256_bytes(np.asarray(mask, dtype=bool).tobytes())
                reached = calls == budget
                manifest = write_episode_manifest(
                    ep_dir,
                    dict(
                        episode_sha256=ep_sha,
                        case=case_name,
                        strategy=method,
                        seed=seed,
                        budget=budget,
                        proposal_cap=proposal_cap,
                        fem_calls=calls,
                        proposals=len(trace),
                        budget_reached=reached,
                        status="complete" if reached else "incomplete",
                        runtime_seconds=elapsed,
                        worker_seconds_sum=worker_sum,
                        fem_seconds_sum=fem_sum,
                        controller_io_seconds=ctrl_io,
                        winner_mask_sha256=mask_sha,
                        search_compliance_r1=float(best_row["compliance"]),
                    ),
                )

            audit = audit_mask_all_solvers(problem, mask)
            row = dict(
                case=case_name,
                strategy=method,
                fem_calls=int(manifest["fem_calls"]),
                proposals=int(manifest["proposals"]),
                budget_reached=bool(manifest["budget_reached"]),
                complete=bool(manifest["status"] == "complete"),
                search_compliance_r1=float(best_row["compliance"]),
                runtime_seconds=float(manifest["runtime_seconds"]),
                worker_seconds_sum=float(manifest["worker_seconds_sum"]),
                fem_seconds_sum=float(manifest["fem_seconds_sum"]),
                controller_io_seconds=float(manifest["controller_io_seconds"]),
                reused=reused_manifest is not None,
                episode_sha256=ep_sha,
                **audit,
            )
            rows.append(row)
            print(
                f"{case_name:20s} {method:18s} calls={row['fem_calls']:2d}/{budget} "
                f"P1_r2={audit['internal_p1_r2']:.6f} (skfem_err={audit['skfem_p1_rel_err']:.2e}) "
                f"Q1_r2={audit['skfem_q1_r2']:.6f} t={row['runtime_seconds']:.2f}s",
                flush=True,
            )

        # GeneralSIMP (masked-domain density + OC baseline)
        ep_dir = episodes_root / f"{case_name}_general_simp"
        simp_ep_sha = episode_fingerprint(
            case_def=case_def,
            strategy_name="general_simp",
            strategy_sha256=strategy_hashes["general_simp"],
            seed=seed,
            budget=budget,
            proposal_cap=budget // 2,
            refinement=refinement,
            evaluator_sha256=eval_hashes,
        )
        reused_manifest = None
        if reuse_root is not None and (reuse_root / f"{case_name}_general_simp").is_dir():
            try:
                reused_manifest = _copy_verified_episode(
                    reuse_root / f"{case_name}_general_simp", ep_dir, simp_ep_sha, budget
                )
            except ValueError as exc:
                print(f"[cache-miss {case_name}_general_simp] {exc}", flush=True)
        if reused_manifest is not None:
            manifest = reused_manifest
            res = json.loads((ep_dir / "summary.json").read_text())
            with np.load(ep_dir / "best.npz", allow_pickle=False) as arc:
                mask = arc["mask"]
        else:
            t0 = time.monotonic()
            res = optimize_general_simp(problem, ep_dir, budget // 2)
            elapsed = time.monotonic() - t0
            trace = json.loads((ep_dir / "trace.json").read_text())
            step_sum = float(sum(r.get("seconds", 0.0) for r in trace))
            ctrl_io = max(0.0, elapsed - step_sum)
            with np.load(ep_dir / "best.npz", allow_pickle=False) as arc:
                mask = arc["mask"]
            mask_sha = sha256_bytes(np.asarray(mask, dtype=bool).tobytes())
            calls = int(res["total_fem_calls"])
            reached = calls == budget
            manifest = write_episode_manifest(
                ep_dir,
                dict(
                    episode_sha256=simp_ep_sha,
                    case=case_name,
                    strategy="general_simp",
                    seed=seed,
                    budget=budget,
                    proposal_cap=budget // 2,
                    fem_calls=calls,
                    proposals=budget // 2,
                    budget_reached=reached,
                    status="complete" if reached else "incomplete",
                    runtime_seconds=elapsed,
                    worker_seconds_sum=0.0,
                    fem_seconds_sum=step_sum,
                    controller_io_seconds=ctrl_io,
                    winner_mask_sha256=mask_sha,
                    search_compliance_r1=float(res["best"]["compliance"]),
                ),
            )
        audit = audit_mask_all_solvers(problem, mask)
        row = dict(
            case=case_name,
            strategy="general_simp",
            fem_calls=int(manifest["fem_calls"]),
            proposals=int(manifest["proposals"]),
            budget_reached=bool(manifest["budget_reached"]),
            complete=bool(manifest["status"] == "complete"),
            search_compliance_r1=float(res["best"]["compliance"]),
            runtime_seconds=float(manifest["runtime_seconds"]),
            worker_seconds_sum=float(manifest["worker_seconds_sum"]),
            fem_seconds_sum=float(manifest["fem_seconds_sum"]),
            controller_io_seconds=float(manifest["controller_io_seconds"]),
            reused=reused_manifest is not None,
            episode_sha256=simp_ep_sha,
            **audit,
        )
        rows.append(row)
        print(
            f"{case_name:20s} {'general_simp':18s} calls={row['fem_calls']:2d}/{budget} "
            f"P1_r2={audit['internal_p1_r2']:.6f} (skfem_err={audit['skfem_p1_rel_err']:.2e}) "
            f"Q1_r2={audit['skfem_q1_r2']:.6f} t={row['runtime_seconds']:.2f}s",
            flush=True,
        )

    print("\n=== 2. Runtime Profiling Breakdown (rectangle_z, 24 FEM calls) ===", flush=True)
    rect_z = cases["rectangle_z"]
    phase6_fn = load_phase6_callable()
    profiling = {}
    for name, fn in (
        ("phase6", phase6_fn),
        ("reference_beso", reference_beso_propose),
        ("parametric_search", parametric_search_propose),
    ):
        inproc = run_inprocess_budget(rect_z, fn, fem_budget=budget, seed=seed)
        sub_row = next(r for r in rows if r["case"] == "rectangle_z" and r["strategy"] == name)
        overhead = max(0.0, sub_row["runtime_seconds"] - inproc["total_seconds"])
        profiling[name] = dict(
            subprocess_total_s=sub_row["runtime_seconds"],
            subprocess_worker_s=sub_row["worker_seconds_sum"],
            subprocess_fem_s=sub_row["fem_seconds_sum"],
            subprocess_controller_io_s=sub_row["controller_io_seconds"],
            inprocess_total_s=inproc["total_seconds"],
            process_and_controller_overhead_s=overhead,
            inprocess_propose_python_s=inproc["propose_seconds"],
            inprocess_fem_solve_s=inproc["fem_seconds"],
            fem_calls=inproc["fem_calls"],
        )
        print(
            f"{name:18s} sub={sub_row['runtime_seconds']:.2f}s "
            f"(worker={sub_row['worker_seconds_sum']:.2f}s, fem={sub_row['fem_seconds_sum']:.2f}s, "
            f"ctrl={sub_row['controller_io_seconds']:.2f}s) "
            f"inproc={inproc['total_seconds']:.2f}s (overhead={overhead:.2f}s)",
            flush=True,
        )
    simp_row = next(r for r in rows if r["case"] == "rectangle_z" and r["strategy"] == "general_simp")
    profiling["general_simp"] = dict(
        inprocess_total_s=simp_row["runtime_seconds"],
        fem_calls=simp_row["fem_calls"],
    )
    print(f"{'general_simp':18s} inproc={simp_row['runtime_seconds']:.2f}s", flush=True)

    print("\n=== 3. Matched Wall-Clock Budget (5.0s in-process, rectangle_z & bracket_z) ===", flush=True)
    wall_results = []
    for case_name in ("rectangle_z", "bracket_z"):
        problem = cases[case_name]
        for name, fn in (("phase6", phase6_fn), ("reference_beso", reference_beso_propose)):
            res = run_inprocess_budget(problem, fn, time_budget=wall_budget_s, seed=seed)
            audit = audit_mask_all_solvers(problem, res["mask"])
            entry = dict(
                case=case_name,
                strategy=name,
                wall_budget_s=wall_budget_s,
                actual_seconds=res["total_seconds"],
                fem_calls=res["fem_calls"],
                proposals=res["proposals"],
                last_improvement_fem_call=res["last_improvement_fem_call"],
                termination_reason=res["termination_reason"],
                **audit,
            )
            wall_results.append(entry)
            print(
                f"{case_name:14s} {name:16s} calls={res['fem_calls']:3d} "
                f"t={res['total_seconds']:.2f}s ({res['termination_reason']}) "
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
            iterations=sres["iterations"],
            final_max_dx=sres["final_max_dx"],
            converged=sres["converged"],
            first_converged_iter=sres["first_converged_iter"],
            last_improvement_fem_call=sres["last_improvement_fem_call"],
            termination_reason=sres["termination_reason"],
            **audit,
        )
        wall_results.append(entry)
        print(
            f"{case_name:14s} {'general_simp':16s} calls={sres['fem_calls']:3d} "
            f"iters={sres['iterations']:3d} t={sres['total_seconds']:.2f}s ({sres['termination_reason']}) "
            f"dx={sres['final_max_dx']:.2e} P1_r2={audit['internal_p1_r2']:.6f} Q1_r2={audit['skfem_q1_r2']:.6f}",
            flush=True,
        )

    max_skfem_err = max(r["skfem_p1_rel_err"] for r in rows)
    summary_body = dict(
        schema_version=2,
        run_id=run_dir.name,
        config_manifest_sha256=config["manifest_sha256"],
        evaluator_sha256=eval_hashes,
        strategy_sha256=strategy_hashes,
        runtime=config["runtime"],
        max_skfem_p1_relative_error=max_skfem_err,
        matched_fem_budget=budget,
        episodes=rows,
        profiling_rectangle_z=profiling,
        matched_wall_clock=wall_results,
    )
    verify_summary_consistency(summary_body)
    summary = dict(summary_body, summary_sha256=manifest_digest(summary_body))
    save(run_dir / "summary.json", summary)
    save(run_dir / "status.json", dict(status="complete", manifest_sha256=config["manifest_sha256"]))
    if publish:
        save(OUT_DIR / "summary.json", summary)
        print(f"\nPublished verified summary to {OUT_DIR / 'summary.json'}", flush=True)
    print(f"Archived run at {run_dir} (max skfem P1 rel err: {max_skfem_err:.2e})", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None, help="Fresh output run directory")
    parser.add_argument("--reuse-from", type=Path, default=None, help="Previous run directory for strict manifest-verified reuse")
    parser.add_argument("--publish", action="store_true", help="Publish verified summary.json to results/phase8-controls/")
    args = parser.parse_args(argv)
    run_study(out_dir=args.out, reuse_from=args.reuse_from, publish=args.publish)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
