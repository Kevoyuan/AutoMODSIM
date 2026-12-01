import json
from pathlib import Path
import runpy
import time
from unittest.mock import patch

import numpy as np
import pytest

from toporesearch.manifest import (
    allocate_run_dir,
    episode_fingerprint,
    verify_reusable_episode,
    write_episode_manifest,
)
from toporesearch.problems import CASES, serialize_problem

PHASE8_SCRIPT = Path(__file__).resolve().parents[1] / "results" / "phase8-controls" / "run_study.py"


def test_allocate_run_dir_is_append_only(tmp_path):
    d1 = allocate_run_dir(tmp_path, "run_001")
    assert d1.is_dir()
    with pytest.raises(FileExistsError):
        allocate_run_dir(tmp_path, "run_001")
    d2 = allocate_run_dir(tmp_path)
    d3 = allocate_run_dir(tmp_path)
    assert d2 != d3 and d2.is_dir() and d3.is_dir()


def test_verify_reusable_episode_rejects_stale_or_tampered_cache(tmp_path):
    ep = tmp_path / "ep"
    ep.mkdir()
    mask = CASES["cantilever_2d"].domain()
    np.savez_compressed(ep / "best.npz", mask=mask)
    (ep / "best.json").write_text(json.dumps({"compliance": 0.1}))
    (ep / "trace.json").write_text(json.dumps([{"fem_calls": 24, "seconds": 0.05}]))

    import hashlib

    mask_sha = hashlib.sha256(mask.astype(bool).tobytes()).hexdigest()
    ep_sha = episode_fingerprint(
        case_def=serialize_problem(CASES["cantilever_2d"]),
        strategy_name="phase6",
        strategy_sha256="abc",
        seed=53,
        budget=24,
        proposal_cap=96,
        refinement=1,
        evaluator_sha256={"fem.py": "111"},
    )
    write_episode_manifest(
        ep,
        dict(
            episode_sha256=ep_sha,
            status="complete",
            budget_reached=True,
            fem_calls=24,
            runtime_seconds=1.25,
            winner_mask_sha256=mask_sha,
        ),
    )

    loaded = verify_reusable_episode(ep, ep_sha, expected_budget=24)
    assert loaded["runtime_seconds"] == 1.25

    # Altered algorithm / solver / case / seed / budget fingerprint
    changed_sha = episode_fingerprint(
        case_def=serialize_problem(CASES["cantilever_2d"]),
        strategy_name="phase6",
        strategy_sha256="abc-modified",
        seed=53,
        budget=24,
        proposal_cap=96,
        refinement=1,
        evaluator_sha256={"fem.py": "111"},
    )
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        verify_reusable_episode(ep, changed_sha, expected_budget=24)

    # Incomplete budget
    with pytest.raises(ValueError, match="fem_calls"):
        verify_reusable_episode(ep, ep_sha, expected_budget=12)

    # Tampered best.npz mask
    bad_mask = mask.copy()
    bad_mask[2, 2] = False
    np.savez_compressed(ep / "best.npz", mask=bad_mask)
    with pytest.raises(ValueError, match="mask checksum mismatch"):
        verify_reusable_episode(ep, ep_sha, expected_budget=24)
    np.savez_compressed(ep / "best.npz", mask=mask)

    # Zero runtime_seconds rejected
    write_episode_manifest(
        ep,
        dict(
            episode_sha256=ep_sha,
            status="complete",
            budget_reached=True,
            fem_calls=24,
            runtime_seconds=0.0,
            winner_mask_sha256=mask_sha,
        ),
    )
    with pytest.raises(ValueError, match="positive wall-clock"):
        verify_reusable_episode(ep, ep_sha, expected_budget=24)

    # Restore valid manifest then verify tampering trace.json, best.json, and SIMP summary.json fails
    (ep / "trace.json").write_text(json.dumps([{"fem_calls": 24, "seconds": 0.05}]))
    (ep / "best.json").write_text(json.dumps({"compliance": 0.1}))
    write_episode_manifest(
        ep,
        dict(
            episode_sha256=ep_sha,
            status="complete",
            budget_reached=True,
            fem_calls=24,
            runtime_seconds=1.25,
            winner_mask_sha256=mask_sha,
            search_compliance_r1=0.1,
        ),
    )
    assert verify_reusable_episode(ep, ep_sha, expected_budget=24)["fem_calls"] == 24

    (ep / "trace.json").write_text(json.dumps([{"fem_calls": 1}]))
    with pytest.raises(ValueError, match="trace.json checksum"):
        verify_reusable_episode(ep, ep_sha, expected_budget=24)
    (ep / "trace.json").write_text(json.dumps([{"fem_calls": 24, "seconds": 0.05}]))

    (ep / "best.json").write_text(json.dumps({"compliance": 999.0}))
    with pytest.raises(ValueError, match="best.json checksum"):
        verify_reusable_episode(ep, ep_sha, expected_budget=24)
    (ep / "best.json").write_text(json.dumps({"compliance": 0.1}))

    (ep / "summary.json").write_text(json.dumps({"total_fem_calls": 1}))
    with pytest.raises(ValueError, match="summary.json"):
        verify_reusable_episode(ep, ep_sha, expected_budget=24)

    # Reject missing SIMP summary when strategy == "general_simp" and simp_summary_sha256 is absent
    (ep / "summary.json").unlink()
    (ep / "trace.json").write_text(
        json.dumps([{"soft_fem_calls": 12, "binary_fem_calls": 12, "seconds": 1.20}])
    )
    write_episode_manifest(
        ep,
        dict(
            episode_sha256=ep_sha,
            strategy="general_simp",
            status="complete",
            budget_reached=True,
            fem_calls=24,
            runtime_seconds=1.25,
            worker_seconds_sum=0.0,
            fem_seconds_sum=1.20,
            controller_io_seconds=0.05,
            winner_mask_sha256=mask_sha,
        ),
    )
    with pytest.raises(ValueError, match="missing or unbound"):
        verify_reusable_episode(ep, ep_sha, expected_budget=24)

    # Restore trace format for non-SIMP timing checks
    (ep / "trace.json").write_text(
        json.dumps([{"fem_calls": 24, "worker_seconds": 0.5, "fem_seconds": 0.5, "seconds": 1.0}])
    )

    # Reject partial timing components (e.g. fem_seconds_sum=100 after dropping controller_io_seconds)
    write_episode_manifest(
        ep,
        dict(
            episode_sha256=ep_sha,
            strategy="phase6",
            status="complete",
            budget_reached=True,
            fem_calls=24,
            runtime_seconds=1.25,
            worker_seconds_sum=0.25,
            fem_seconds_sum=100.0,
            winner_mask_sha256=mask_sha,
        ),
    )
    with pytest.raises(ValueError, match="incomplete timing breakdown"):
        verify_reusable_episode(ep, ep_sha, expected_budget=24)

    # Reject negative timing component even if manifest checksum was re-signed
    write_episode_manifest(
        ep,
        dict(
            episode_sha256=ep_sha,
            strategy="phase6",
            status="complete",
            budget_reached=True,
            fem_calls=24,
            runtime_seconds=1.25,
            worker_seconds_sum=-1.0,
            fem_seconds_sum=2.20,
            controller_io_seconds=0.05,
            winner_mask_sha256=mask_sha,
        ),
    )
    with pytest.raises(ValueError, match="invalid worker_seconds_sum"):
        verify_reusable_episode(ep, ep_sha, expected_budget=24)

    # Reject mismatched timing component sum
    write_episode_manifest(
        ep,
        dict(
            episode_sha256=ep_sha,
            strategy="phase6",
            status="complete",
            budget_reached=True,
            fem_calls=24,
            runtime_seconds=1.25,
            worker_seconds_sum=0.5,
            fem_seconds_sum=0.5,
            controller_io_seconds=0.05,
            winner_mask_sha256=mask_sha,
        ),
    )
    with pytest.raises(ValueError, match="reconcile"):
        verify_reusable_episode(ep, ep_sha, expected_budget=24)

    # Reject balanced manifest timings that disagree with bound trace sums
    write_episode_manifest(
        ep,
        dict(
            episode_sha256=ep_sha,
            strategy="phase6",
            status="complete",
            budget_reached=True,
            fem_calls=24,
            runtime_seconds=1.25,
            worker_seconds_sum=0.8,
            fem_seconds_sum=0.2,
            controller_io_seconds=0.25,
            winner_mask_sha256=mask_sha,
        ),
    )
    with pytest.raises(ValueError, match="disagrees with trace"):
        verify_reusable_episode(ep, ep_sha, expected_budget=24)

    # Reject SIMP trace containing unexpected worker_seconds even when manifest worker_seconds_sum=0
    (ep / "trace.json").write_text(
        json.dumps([{"soft_fem_calls": 12, "binary_fem_calls": 12, "seconds": 1.20, "worker_seconds": 0.01}])
    )
    (ep / "summary.json").write_text(json.dumps({"total_fem_calls": 24, "best": {"compliance": 0.1}}))
    write_episode_manifest(
        ep,
        dict(
            episode_sha256=ep_sha,
            strategy="general_simp",
            status="complete",
            budget_reached=True,
            fem_calls=24,
            runtime_seconds=1.25,
            worker_seconds_sum=0.0,
            fem_seconds_sum=1.20,
            controller_io_seconds=0.05,
            winner_mask_sha256=mask_sha,
            search_compliance_r1=0.1,
        ),
    )
    with pytest.raises(ValueError, match="unexpected worker/fem timing"):
        verify_reusable_episode(ep, ep_sha, expected_budget=24)
    (ep / "summary.json").unlink()

    # Reject NaN compliance and per-step worker+fem > step seconds
    (ep / "trace.json").write_text(
        json.dumps([{"fem_calls": 24, "worker_seconds": 0.5, "fem_seconds": 0.5, "seconds": 0.8}])
    )
    write_episode_manifest(
        ep,
        dict(
            episode_sha256=ep_sha,
            strategy="phase6",
            status="complete",
            budget_reached=True,
            fem_calls=24,
            runtime_seconds=1.25,
            worker_seconds_sum=0.5,
            fem_seconds_sum=0.5,
            controller_io_seconds=0.25,
            winner_mask_sha256=mask_sha,
        ),
    )
    with pytest.raises(ValueError, match="exceeds step seconds"):
        verify_reusable_episode(ep, ep_sha, expected_budget=24)

    (ep / "trace.json").write_text(
        json.dumps([{"fem_calls": 24, "worker_seconds": 0.5, "fem_seconds": 0.5, "seconds": 1.0}])
    )
    (ep / "best.json").write_text(json.dumps({"compliance": float("nan")}))
    write_episode_manifest(
        ep,
        dict(
            episode_sha256=ep_sha,
            strategy="phase6",
            status="complete",
            budget_reached=True,
            fem_calls=24,
            runtime_seconds=1.25,
            worker_seconds_sum=0.5,
            fem_seconds_sum=0.5,
            controller_io_seconds=0.25,
            winner_mask_sha256=mask_sha,
            search_compliance_r1=0.1,
        ),
    )
    with pytest.raises(ValueError, match="non-finite"):
        verify_reusable_episode(ep, ep_sha, expected_budget=24)

    # Also reject NaN best.json without search_compliance_r1, NaN trace compliance,
    # missing manifest timings with SIMP worker_seconds or non-SIMP overlap/partial overrun
    write_episode_manifest(
        ep,
        dict(
            episode_sha256=ep_sha,
            strategy="phase6",
            status="complete",
            budget_reached=True,
            fem_calls=24,
            runtime_seconds=1.25,
            winner_mask_sha256=mask_sha,
        ),
    )
    with pytest.raises(ValueError, match="non-finite"):
        verify_reusable_episode(ep, ep_sha, expected_budget=24)

    (ep / "best.json").write_text(json.dumps({"compliance": 0.1}))
    (ep / "trace.json").write_text(
        json.dumps([{"fem_calls": 24, "compliance": float("nan"), "worker_seconds": 0.5, "fem_seconds": 0.5, "seconds": 1.0}])
    )
    write_episode_manifest(
        ep,
        dict(
            episode_sha256=ep_sha,
            strategy="phase6",
            status="complete",
            budget_reached=True,
            fem_calls=24,
            runtime_seconds=1.25,
            winner_mask_sha256=mask_sha,
        ),
    )
    with pytest.raises(ValueError, match="non-finite"):
        verify_reusable_episode(ep, ep_sha, expected_budget=24)

    # Non-SIMP partial overrun (one row omits seconds)
    (ep / "trace.json").write_text(
        json.dumps([
            {"fem_calls": 12, "worker_seconds": 0.5, "fem_seconds": 0.5, "seconds": 1.20},
            {"fem_calls": 12, "worker_seconds": 0.2, "fem_seconds": 0.1},
        ])
    )
    write_episode_manifest(
        ep,
        dict(
            episode_sha256=ep_sha,
            strategy="phase6",
            status="complete",
            budget_reached=True,
            fem_calls=24,
            runtime_seconds=1.25,
            winner_mask_sha256=mask_sha,
        ),
    )
    with pytest.raises(ValueError, match="exceed runtime_seconds"):
        verify_reusable_episode(ep, ep_sha, expected_budget=24)

    # Non-SIMP step overlap without manifest timings
    (ep / "trace.json").write_text(
        json.dumps([{"fem_calls": 24, "worker_seconds": 0.5, "fem_seconds": 0.5, "seconds": 0.8}])
    )
    write_episode_manifest(
        ep,
        dict(
            episode_sha256=ep_sha,
            strategy="phase6",
            status="complete",
            budget_reached=True,
            fem_calls=24,
            runtime_seconds=1.25,
            winner_mask_sha256=mask_sha,
        ),
    )
    with pytest.raises(ValueError, match="exceeds step seconds"):
        verify_reusable_episode(ep, ep_sha, expected_budget=24)

    # SIMP trace worker_seconds without manifest timings
    (ep / "trace.json").write_text(
        json.dumps([{"soft_fem_calls": 12, "binary_fem_calls": 12, "seconds": 1.0, "worker_seconds": 0.01}])
    )
    (ep / "summary.json").write_text(json.dumps({"total_fem_calls": 24, "best": {"compliance": 0.1}}))
    write_episode_manifest(
        ep,
        dict(
            episode_sha256=ep_sha,
            strategy="general_simp",
            status="complete",
            budget_reached=True,
            fem_calls=24,
            runtime_seconds=1.25,
            winner_mask_sha256=mask_sha,
        ),
    )
    with pytest.raises(ValueError, match="unexpected worker/fem timing"):
        verify_reusable_episode(ep, ep_sha, expected_budget=24)


def test_phase8_consistency_check_and_unbounded_simp_wall_clock():
    mod = runpy.run_path(str(PHASE8_SCRIPT))
    verify = mod["verify_summary_consistency"]

    good = {
        "episodes": [
            {
                "case": "rectangle_z",
                "strategy": "phase6",
                "runtime_seconds": 5.0,
                "worker_seconds_sum": 4.2,
                "fem_seconds_sum": 0.7,
                "controller_io_seconds": 0.1,
            },
            {
                "case": "rectangle_z",
                "strategy": "general_simp",
                "runtime_seconds": 0.8,
                "worker_seconds_sum": 0.0,
                "fem_seconds_sum": 0.7,
                "controller_io_seconds": 0.1,
            },
        ],
        "profiling_rectangle_z": {
            "phase6": {
                "subprocess_total_s": 5.0,
                "subprocess_worker_s": 4.2,
                "subprocess_fem_s": 0.7,
                "subprocess_controller_io_s": 0.1,
                "inprocess_total_s": 1.2,
                "inprocess_propose_python_s": 0.1,
                "inprocess_fem_solve_s": 1.1,
                "process_and_controller_overhead_s": 3.8,
            },
            "general_simp": {"inprocess_total_s": 0.8},
        },
        "matched_wall_clock": [{"termination_reason": "wall_clock_budget"}],
    }
    verify(good)

    bad_neg = json.loads(json.dumps(good))
    bad_neg["episodes"][0]["fem_seconds_sum"] = -1.0
    with pytest.raises(ValueError, match="negative"):
        verify(bad_neg)

    bad_sum = json.loads(json.dumps(good))
    bad_sum["profiling_rectangle_z"]["phase6"]["subprocess_worker_s"] = 1.0
    with pytest.raises(ValueError, match="subprocess_worker_s"):
        verify(bad_sum)

    bad_zero = json.loads(json.dumps(good))
    bad_zero["episodes"][0]["runtime_seconds"] = 0.0
    with pytest.raises(ValueError, match="invalid runtime_seconds"):
        verify(bad_zero)

    bad_mismatch = json.loads(json.dumps(good))
    bad_mismatch["profiling_rectangle_z"]["phase6"]["subprocess_total_s"] = 53.0
    with pytest.raises(ValueError, match="subprocess_total_s"):
        verify(bad_mismatch)

    bad_nan = json.loads(json.dumps(good))
    bad_nan["profiling_rectangle_z"]["phase6"]["inprocess_total_s"] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        verify(bad_nan)

    bad_gt = json.loads(json.dumps(good))
    bad_gt["profiling_rectangle_z"]["phase6"]["inprocess_fem_solve_s"] = 5.0
    with pytest.raises(ValueError, match="exceeds inprocess_total_s"):
        verify(bad_gt)

    bad_tiny_gt = json.loads(json.dumps(good))
    bad_tiny_gt["profiling_rectangle_z"]["phase6"]["inprocess_fem_solve_s"] = (
        bad_tiny_gt["profiling_rectangle_z"]["phase6"]["inprocess_total_s"] + 5e-7
    )
    with pytest.raises(ValueError, match="exceeds inprocess_total_s"):
        verify(bad_tiny_gt)

    # Verify run_simp_time_budget runs past 200 iterations when time permits (no 200-iter cap)
    run_simp_time_budget = mod["run_simp_time_budget"]
    problem = CASES["cantilever_3d"]
    calls = {"n": 0}

    class FakeSolver:
        def __init__(self, prob):
            self.n = int(prob.domain().sum())

        def initial(self):
            return np.full(self.n, 0.5)

        def solve(self, x):
            calls["n"] += 1
            return 1.0, np.zeros_like(x), x, np.array([1.0])

        def project(self, density):
            return problem.domain()

        def update(self, x, dc):
            return x

    with patch.dict(run_simp_time_budget.__globals__, GeneralSIMP=FakeSolver), patch.dict(
        run_simp_time_budget.__globals__,
        evaluate=lambda prob, mask, refinement=1: ({"feasible": True, "compliance": 1.0}, {}),
    ):
        res = run_simp_time_budget(problem, 0.15)
    assert res["iterations"] > 200
    assert res["termination_reason"] == "wall_clock_budget"
    assert res["converged"] is True
    assert res["final_max_dx"] == 0.0
