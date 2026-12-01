"""Phase 9 study: component ablation (AI prior vs BESO vs anisotropic/symmetry),
Reference BESO sensitivity, and boundary-condition generalization benchmarks.
"""

import argparse
from pathlib import Path
import time

from toporesearch.ablation import get_ablation_variants, run_ablation_episode
from toporesearch.baselines import (
    make_reference_beso_source,
    optimize_general_simp,
)
from toporesearch.comparison import manifest_digest
from toporesearch.cross_solver import solve_skfem_p1, solve_skfem_q1
from toporesearch.engine import save
from toporesearch.fem import evaluate
from toporesearch.manifest import (
    allocate_run_dir,
    runtime_environment,
    sha256_bytes,
    study_fingerprints,
)
from toporesearch.problems import (
    HoledCantileverProblem,
    MountingBracketProblem,
    Problem,
    SimplySupportedProblem,
    serialize_problem,
)
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent


def build_phase8_cases():
    return {
        "rectangle_z": Problem("cantilever_3d", (11, 5, 4), load_axes=(2,)),
        "rectangle_yz": Problem("cantilever_3d", (11, 5, 4), load_axes=(1, 2)),
        "bracket_z": Problem("bracket_3d", (10, 6, 3), load_axes=(2,)),
        "bracket_yz": Problem("bracket_3d", (10, 6, 3), load_axes=(1, 2)),
        "holed_cantilever_z": HoledCantileverProblem(
            "holed_cantilever_3d", (11, 6, 3), fraction=0.75, load_axes=(2,)
        ),
    }


def build_bc_generalization_cases():
    return {
        "simply_supported_bridge": SimplySupportedProblem(
            "simply_supported_bridge", (12, 5, 3), fraction=0.65, load_axes=(1,)
        ),
        "mounting_bracket_biaxial": MountingBracketProblem(
            "mounting_bracket_biaxial", (10, 6, 3), fraction=0.70, load_axes=(1, 2)
        ),
    }


def audit_mask_all_solvers(problem, mask):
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


def _compile(src: str):
    ns = {}
    exec(compile(src, "sensitivity_beso.py", "exec"), ns)
    return ns["propose_design"]


def run_ablation_study(*, out_dir: Path = None, publish: bool = False):
    phase8_cases = build_phase8_cases()
    bc_cases = build_bc_generalization_cases()
    variants = get_ablation_variants()
    seed = 53
    ablation_budget = 100
    checkpoints = (1, 5, 10, 24, 50, 100)
    audit_checkpoints = (1, 24, 100)

    if out_dir is None:
        run_dir = allocate_run_dir(ROOT / "runs" / "phase9-ablation")
    else:
        run_dir = Path(out_dir)
        run_dir.mkdir(parents=True, exist_ok=False)

    eval_hashes = study_fingerprints(extra_files=(Path(__file__),))
    config_body = dict(
        schema_version=2,
        run_id=run_dir.name,
        seed=seed,
        ablation_budget=ablation_budget,
        checkpoints=list(checkpoints),
        audit_checkpoints=list(audit_checkpoints),
        phase8_cases={k: serialize_problem(v) for k, v in phase8_cases.items()},
        bc_cases={k: serialize_problem(v) for k, v in bc_cases.items()},
        evaluator_sha256=eval_hashes,
        runtime=runtime_environment(),
    )
    config = dict(config_body, manifest_sha256=manifest_digest(config_body))
    save(run_dir / "config.json", config)
    save(run_dir / "status.json", dict(status="running", manifest_sha256=config["manifest_sha256"]))

    print(f"Phase 9 Ablation Run directory: {run_dir}", flush=True)
    print("=== A. 6-Variant Component Ablation (100 FEM calls) ===", flush=True)
    ablation_rows = []
    for case_name, problem in phase8_cases.items():
        for variant_name, fn in variants.items():
            res = run_ablation_episode(
                problem,
                fn,
                fem_budget=ablation_budget,
                checkpoints=checkpoints,
                audit_checkpoints=audit_checkpoints,
                seed=seed,
                refinement=1,
            )
            audited_checkpoints = {}
            for cp, mask in sorted(res["checkpoint_masks"].items()):
                audited_checkpoints[str(cp)] = audit_mask_all_solvers(problem, mask)
            row = dict(
                case=case_name,
                variant=variant_name,
                fem_calls=res["fem_calls"],
                proposals=res["proposals"],
                invalid_proposals=res["invalid_proposals"],
                unique_masks_evaluated=res["unique_masks_evaluated"],
                duplicate_proposals=res["duplicate_proposals"],
                last_improvement_fem_call=res["last_improvement_fem_call"],
                runtime_seconds=res["runtime_seconds"],
                checkpoints=res["checkpoints"],
                audited_checkpoints=audited_checkpoints,
            )
            ablation_rows.append(row)
            c1 = audited_checkpoints.get("1", {}).get("internal_p1_r2")
            c24 = audited_checkpoints.get("24", {}).get("internal_p1_r2")
            c100 = audited_checkpoints.get("100", {}).get("internal_p1_r2")
            print(
                f"{case_name:20s} {variant_name:22s} calls={res['fem_calls']:3d} "
                f"uniq={res['unique_masks_evaluated']:3d} dup={res['duplicate_proposals']:2d} "
                f"last_imp={res['last_improvement_fem_call']:2d} "
                f"P1_r2(1/24/100)={c1:.5f}/{c24:.5f}/{c100:.5f}",
                flush=True,
            )

    print("\n=== B. Reference BESO Hyperparameter Sensitivity (24 FEM calls) ===", flush=True)
    sensitivity_rows = []
    for case_name in ("rectangle_z", "bracket_z"):
        problem = phase8_cases[case_name]
        for radius in (1.2, 1.5, 2.0):
            for max_swap_frac in (0.02, 0.04, 0.06):
                fn = _compile(make_reference_beso_source(radius=radius, max_swap_frac=max_swap_frac))
                res = run_ablation_episode(
                    problem, fn, fem_budget=24, checkpoints=(1, 24), audit_checkpoints=(24,), seed=seed
                )
                audit = audit_mask_all_solvers(problem, res["best_mask"])
                entry = dict(
                    case=case_name,
                    radius=radius,
                    max_swap_frac=max_swap_frac,
                    fem_calls=res["fem_calls"],
                    runtime_seconds=res["runtime_seconds"],
                    **audit,
                )
                sensitivity_rows.append(entry)
                print(
                    f"{case_name:14s} r={radius:.1f} frac={max_swap_frac:.2f} "
                    f"P1_r2={audit['internal_p1_r2']:.6f} Q1_r2={audit['skfem_q1_r2']:.6f}",
                    flush=True,
                )

    print("\n=== C. Non-Cantilever Boundary-Condition Generalization (24 FEM calls) ===", flush=True)
    bc_rows = []
    simp_root = run_dir / "bc_simp"
    simp_root.mkdir()
    for case_name, problem in bc_cases.items():
        for name in ("full_phase6", "reference_beso"):
            res = run_ablation_episode(
                problem, variants[name], fem_budget=24, checkpoints=(1, 24), audit_checkpoints=(24,), seed=seed
            )
            audit = audit_mask_all_solvers(problem, res["best_mask"])
            entry = dict(
                case=case_name,
                bc_type=problem.bc_type,
                strategy=name,
                fem_calls=res["fem_calls"],
                runtime_seconds=res["runtime_seconds"],
                **audit,
            )
            bc_rows.append(entry)
            print(
                f"{case_name:26s} {name:16s} P1_r2={audit['internal_p1_r2']:.6f} "
                f"(skfem_err={audit['skfem_p1_rel_err']:.2e}) Q1_r2={audit['skfem_q1_r2']:.6f}",
                flush=True,
            )
        t0 = time.monotonic()
        sres = optimize_general_simp(problem, simp_root / case_name, 12)
        elapsed = time.monotonic() - t0
        with np.load(simp_root / case_name / "best.npz", allow_pickle=False) as arc:
            mask = arc["mask"]
        audit = audit_mask_all_solvers(problem, mask)
        entry = dict(
            case=case_name,
            bc_type=problem.bc_type,
            strategy="general_simp",
            fem_calls=int(sres["total_fem_calls"]),
            runtime_seconds=elapsed,
            **audit,
        )
        bc_rows.append(entry)
        print(
            f"{case_name:26s} {'general_simp':16s} P1_r2={audit['internal_p1_r2']:.6f} "
            f"(skfem_err={audit['skfem_p1_rel_err']:.2e}) Q1_r2={audit['skfem_q1_r2']:.6f}",
            flush=True,
        )

    max_skfem_err = max(
        [
            max(cp["skfem_p1_rel_err"] for cp in r["audited_checkpoints"].values())
            for r in ablation_rows
        ]
        + [r["skfem_p1_rel_err"] for r in sensitivity_rows]
        + [r["skfem_p1_rel_err"] for r in bc_rows]
    )
    summary_body = dict(
        schema_version=2,
        run_id=run_dir.name,
        config_manifest_sha256=config["manifest_sha256"],
        evaluator_sha256=eval_hashes,
        runtime=config["runtime"],
        max_skfem_p1_relative_error=max_skfem_err,
        ablation=ablation_rows,
        reference_beso_sensitivity=sensitivity_rows,
        bc_generalization=bc_rows,
    )
    summary = dict(summary_body, summary_sha256=manifest_digest(summary_body))
    save(run_dir / "summary.json", summary)
    save(run_dir / "status.json", dict(status="complete", manifest_sha256=config["manifest_sha256"]))
    if publish:
        save(OUT_DIR / "summary.json", summary)
        print(f"\nPublished Phase 9 summary to {OUT_DIR / 'summary.json'}", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args(argv)
    run_ablation_study(out_dir=args.out, publish=args.publish)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
