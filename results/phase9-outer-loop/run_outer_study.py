"""Phase 9 Outer-Loop Control Study: LLM (Codex gpt-6.2-sol medium) vs
Non-LLM algorithm discovery (Evolution & Random Search) under matched
development FEM budget on non-cantilever boundary conditions.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys

from toporesearch.baselines import REFERENCE_BESO_SOURCE
from toporesearch.comparison import manifest_digest
from toporesearch.engine import save
from toporesearch.manifest import (
    allocate_run_dir,
    runtime_environment,
    sha256_text,
    study_fingerprints,
)
from toporesearch.outer_study import evaluate_outer_winners, run_outer_loop
from toporesearch.problems import (
    MountingBracketProblem,
    SimplySupportedProblem,
    serialize_problem,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
PHASE6_SRC = (ROOT / "results" / "phase6-load-aware" / "run1" / "accepted.py").read_text()


def build_dev_cases():
    return {
        "bridge_dev": SimplySupportedProblem(
            "bridge_dev", (10, 5, 3), fraction=0.65, load_axes=(1,)
        ),
        "mount_dev": MountingBracketProblem(
            "mount_dev", (9, 6, 3), fraction=0.70, load_axes=(1,)
        ),
    }


def build_heldout_cases():
    return {
        "bridge_heldout_long": SimplySupportedProblem(
            "bridge_heldout_long", (14, 5, 3), fraction=0.60, load_axes=(1,)
        ),
        "bridge_heldout_deep": SimplySupportedProblem(
            "bridge_heldout_deep", (12, 6, 3), fraction=0.65, load_axes=(1,)
        ),
        "mount_heldout_biaxial": MountingBracketProblem(
            "mount_heldout_biaxial", (10, 6, 3), fraction=0.70, load_axes=(1, 2)
        ),
    }


def run_outer_control_study(
    *,
    out_dir: Path = None,
    publish: bool = False,
    iterations: int = 6,
    episode_budget: int = 6,
    eval_budget: int = 24,
    codex_model: str = "gpt-6.2-sol",
    codex_effort: str = "medium",
    experiment_seconds: int = 240,
):
    dev_cases = build_dev_cases()
    heldout_cases = build_heldout_cases()
    dev_seeds = (11, 29)
    eval_seed = 53

    if out_dir is None:
        run_dir = allocate_run_dir(ROOT / "runs" / "phase9-outer-loop")
    else:
        run_dir = Path(out_dir)
        run_dir.mkdir(parents=True, exist_ok=False)

    eval_hashes = study_fingerprints(extra_files=(Path(__file__),))
    config_body = dict(
        schema_version=2,
        run_id=run_dir.name,
        iterations=iterations,
        episode_budget=episode_budget,
        dev_fem_budget_per_trajectory=iterations * len(dev_cases) * len(dev_seeds) * episode_budget,
        dev_seeds=list(dev_seeds),
        eval_budget=eval_budget,
        eval_seed=eval_seed,
        codex_model=codex_model,
        codex_effort=codex_effort,
        initial_strategy="reference_beso",
        initial_source_sha256=sha256_text(REFERENCE_BESO_SOURCE),
        dev_cases={k: serialize_problem(v) for k, v in dev_cases.items()},
        heldout_cases={k: serialize_problem(v) for k, v in heldout_cases.items()},
        evaluator_sha256=eval_hashes,
        runtime=runtime_environment(),
    )
    config = dict(config_body, manifest_sha256=manifest_digest(config_body))
    save(run_dir / "config.json", config)
    save(run_dir / "status.json", dict(status="running", manifest_sha256=config["manifest_sha256"]))

    trajectories_spec = [
        (
            "llm_codex_run1",
            "llm_codex",
            [
                sys.executable, "-m", "toporesearch.cli", "codex-editor",
                "--model", codex_model, "--effort", codex_effort,
            ],
            ("HOME", "CODEX_HOME", "OPENAI_API_KEY", "CODEX_API_KEY"),
        ),
        (
            "llm_codex_run2",
            "llm_codex",
            [
                sys.executable, "-m", "toporesearch.cli", "codex-editor",
                "--model", codex_model, "--effort", codex_effort,
            ],
            ("HOME", "CODEX_HOME", "OPENAI_API_KEY", "CODEX_API_KEY"),
        ),
        (
            "non_llm_evolution_run1",
            "non_llm_evolution",
            [sys.executable, "-m", "toporesearch.outer_baselines", "--mode", "evolution", "--seed", "101"],
            (),
        ),
        (
            "non_llm_evolution_run2",
            "non_llm_evolution",
            [sys.executable, "-m", "toporesearch.outer_baselines", "--mode", "evolution", "--seed", "102"],
            (),
        ),
        (
            "non_llm_random_run1",
            "non_llm_random",
            [sys.executable, "-m", "toporesearch.outer_baselines", "--mode", "random_search", "--seed", "201"],
            (),
        ),
        (
            "non_llm_random_run2",
            "non_llm_random",
            [sys.executable, "-m", "toporesearch.outer_baselines", "--mode", "random_search", "--seed", "202"],
            (),
        ),
    ]

    traj_root = run_dir / "trajectories"
    traj_root.mkdir()
    trajectory_summaries = []
    winner_sources = {
        "reference_beso": REFERENCE_BESO_SOURCE,
        "phase6_cantilever_transfer": PHASE6_SRC,
    }

    print(f"Phase 9 Outer-Loop Study directory: {run_dir}", flush=True)
    for traj_name, method_family, cmd, env_keys in trajectories_spec:
        print(f"\n--- Running trajectory: {traj_name} ({method_family}) ---", flush=True)
        t_dir = traj_root / traj_name
        tsum = run_outer_loop(
            t_dir,
            dev_cases=dev_cases,
            dev_seeds=dev_seeds,
            iterations=iterations,
            episode_budget=episode_budget,
            initial_source=REFERENCE_BESO_SOURCE,
            editor_cmd=cmd,
            editor_env=env_keys,
            refinement=1,
            experiment_seconds=experiment_seconds,
            total_seconds=3600,
        )
        entry = dict(trajectory=traj_name, family=method_family, **tsum)
        trajectory_summaries.append(entry)
        print(
            f"Finished {traj_name}: status={tsum['status']} winner={tsum['winner']} "
            f"score={tsum['winner_score']:.4f} (imp={tsum['improvement_vs_baseline_pct']:+.2f}%) "
            f"kept={tsum['kept_revisions']}/{tsum['total_revisions']} fem={tsum['fem_calls']} "
            f"tokens={tsum['total_tokens_used']} t={tsum['total_runtime_seconds']:.1f}s",
            flush=True,
        )
        if (t_dir / "accepted.py").is_file():
            winner_sources[traj_name] = (t_dir / "accepted.py").read_text()

    print("\n=== Evaluating Frozen Outer-Loop Winners on Held-Out Boundary Conditions ===", flush=True)
    heldout_rows = evaluate_outer_winners(
        winner_sources,
        heldout_cases,
        run_dir / "heldout_eval",
        fem_budget=eval_budget,
        seed=eval_seed,
        include_general_simp=True,
    )
    for row in heldout_rows:
        p1 = f"{row['internal_p1_r2']:.6f}" if row["internal_p1_r2"] is not None else "FAILED"
        q1 = f"{row['skfem_q1_r2']:.6f}" if row["skfem_q1_r2"] is not None else "FAILED"
        print(f"{row['case']:24s} {row['strategy']:26s} P1_r2={p1} Q1_r2={q1}", flush=True)

    valid_errs = [r["skfem_p1_rel_err"] for r in heldout_rows if r["skfem_p1_rel_err"] is not None]
    max_skfem_err = max(valid_errs) if valid_errs else None
    summary_body = dict(
        schema_version=2,
        run_id=run_dir.name,
        config_manifest_sha256=config["manifest_sha256"],
        evaluator_sha256=eval_hashes,
        runtime=config["runtime"],
        max_skfem_p1_relative_error=max_skfem_err,
        trajectories=trajectory_summaries,
        heldout_evaluation=heldout_rows,
    )
    summary = dict(summary_body, summary_sha256=manifest_digest(summary_body))
    save(run_dir / "summary.json", summary)
    save(run_dir / "status.json", dict(status="complete", manifest_sha256=config["manifest_sha256"]))

    if publish:
        save(OUT_DIR / "summary.json", summary)
        pub_traj = OUT_DIR / "trajectories"
        if pub_traj.exists():
            shutil.rmtree(pub_traj)
        pub_traj.mkdir()
        for traj_name, _, _, _ in trajectories_spec:
            src_t = traj_root / traj_name
            dst_t = pub_traj / traj_name
            dst_t.mkdir()
            for fname in ("config.json", "history.json", "results.tsv", "summary.json", "accepted.py"):
                if (src_t / fname).is_file():
                    shutil.copy2(src_t / fname, dst_t / fname)
        print(f"\nPublished Phase 9 Outer-Loop artifacts to {OUT_DIR}", flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--episode-budget", type=int, default=6)
    parser.add_argument("--eval-budget", type=int, default=24)
    parser.add_argument("--codex-model", default="gpt-6.2-sol")
    parser.add_argument("--codex-effort", default="medium")
    args = parser.parse_args(argv)
    run_outer_control_study(
        out_dir=args.out,
        publish=args.publish,
        iterations=args.iterations,
        episode_budget=args.episode_budget,
        eval_budget=args.eval_budget,
        codex_model=args.codex_model,
        codex_effort=args.codex_effort,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
