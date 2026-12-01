"""Unified experiment manifest, provenance fingerprints, and append-only archiving."""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import uuid

import numpy as np
import scipy

from .comparison import manifest_digest
from .engine import PACKAGE, fingerprints, save

MANIFEST_SCHEMA_VERSION = 2


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def study_fingerprints(extra_files=()) -> dict:
    """Return SHA-256 digests for core engine modules plus extended study modules."""
    hashes = dict(fingerprints())
    for name in ("baselines.py", "cross_solver.py", "simp.py", "manifest.py", "sandbox.py", "ablation.py", "outer_baselines.py", "outer_study.py"):
        path = PACKAGE / name
        if path.is_file():
            hashes[name] = sha256_bytes(path.read_bytes())
    for extra in extra_files:
        p = Path(extra)
        if p.is_file():
            hashes[str(p.name)] = sha256_bytes(p.read_bytes())
    return hashes


def _git_state() -> dict:
    root = PACKAGE.parent
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=root, stderr=subprocess.DEVNULL, text=True
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def runtime_environment() -> dict:
    """Capture host Python, numerical library versions, BLAS thread env, and git state."""
    try:
        import skfem

        skfem_ver = skfem.__version__
    except ImportError:
        skfem_ver = None
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "system": platform.system(),
        "machine": platform.machine(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "skfem": skfem_ver,
        "threads": {
            key: os.getenv(key)
            for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
        },
        "git": _git_state(),
    }


def allocate_run_dir(base_dir: Path, run_id: str = None) -> Path:
    """Create a unique, non-overwriting run directory under base_dir."""
    base_dir = Path(base_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    if run_id is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"run_{stamp}_{uuid.uuid4().hex[:8]}"
    out = base_dir / run_id
    out.mkdir(parents=True, exist_ok=False)
    return out


def episode_fingerprint(
    *,
    case_def: dict,
    strategy_name: str,
    strategy_sha256: str,
    seed: int,
    budget: int,
    proposal_cap: int,
    refinement: int,
    evaluator_sha256: dict,
) -> str:
    """Compute a deterministic SHA-256 fingerprint binding all episode inputs."""
    payload = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "case": case_def,
        "strategy_name": strategy_name,
        "strategy_sha256": strategy_sha256,
        "seed": int(seed),
        "budget": int(budget),
        "proposal_cap": int(proposal_cap),
        "refinement": int(refinement),
        "evaluator_sha256": evaluator_sha256,
    }
    return manifest_digest(payload)


def write_episode_manifest(ep_dir: Path, payload: dict) -> dict:
    """Seal and atomically persist an episode manifest.json with bound artifact digests."""
    ep_dir = Path(ep_dir)
    clean = {k: v for k, v in payload.items() if k != "manifest_sha256"}
    clean["schema_version"] = MANIFEST_SCHEMA_VERSION
    if (ep_dir / "trace.json").is_file():
        clean["trace_sha256"] = sha256_bytes((ep_dir / "trace.json").read_bytes())
    if (ep_dir / "best.json").is_file():
        clean["best_json_sha256"] = sha256_bytes((ep_dir / "best.json").read_bytes())
    if (ep_dir / "summary.json").is_file():
        clean["simp_summary_sha256"] = sha256_bytes((ep_dir / "summary.json").read_bytes())
    sealed = dict(clean, manifest_sha256=manifest_digest(clean))
    save(ep_dir / "manifest.json", sealed)
    return sealed


def _finite_nonneg(raw, name: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"cached manifest/trace has non-numeric {name}: {raw!r}")
    val = float(raw)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"cached manifest/trace has invalid {name}: {raw!r}")
    return val


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"non-finite JSON constant not allowed: {token!r}")


def verify_reusable_episode(
    ep_dir: Path,
    expected_episode_sha256: str,
    *,
    expected_budget: int,
) -> dict:
    """Strictly verify a cached episode directory before reuse.

    Rejects missing manifests, checksum mismatches, altered case/strategy/solver/seed/
    budget/refinement inputs, incomplete runs, missing timings, or altered trace/best/mask files.
    """
    ep_dir = Path(ep_dir)
    manifest_path = ep_dir / "manifest.json"
    trace_path = ep_dir / "trace.json"
    best_json_path = ep_dir / "best.json"
    best_npz_path = ep_dir / "best.npz"
    for req in (manifest_path, trace_path, best_json_path, best_npz_path):
        if not req.is_file():
            raise ValueError(f"missing required episode artifact: {req.name}")

    manifest = json.loads(manifest_path.read_text(), parse_constant=_reject_json_constant)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError("unsupported or missing episode manifest schema")
    recorded_digest = manifest.get("manifest_sha256")
    check_body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if recorded_digest != manifest_digest(check_body):
        raise ValueError("episode manifest checksum mismatch")
    if manifest.get("episode_sha256") != expected_episode_sha256:
        raise ValueError("episode input fingerprint mismatch (case, strategy, solver, seed, or budget changed)")
    if manifest.get("status") != "complete" or not manifest.get("budget_reached"):
        raise ValueError("cached episode did not complete its full budget")
    if int(manifest.get("fem_calls", -1)) != int(expected_budget):
        raise ValueError(f"cached fem_calls {manifest.get('fem_calls')} != expected {expected_budget}")

    raw_rt = manifest.get("runtime_seconds")
    if isinstance(raw_rt, bool) or not isinstance(raw_rt, (int, float)):
        raise ValueError("cached episode lacks positive wall-clock runtime_seconds")
    runtime_s = float(raw_rt)
    if not np.isfinite(runtime_s) or runtime_s <= 0.0:
        raise ValueError("cached episode lacks positive wall-clock runtime_seconds")

    timing_fields = ("worker_seconds_sum", "fem_seconds_sum", "controller_io_seconds")
    present_keys = [k for k in timing_fields if k in manifest]
    if present_keys and len(present_keys) != len(timing_fields):
        raise ValueError("cached episode has incomplete timing breakdown")
    timings = {}
    for key in present_keys:
        val = _finite_nonneg(manifest[key], key)
        if val > runtime_s:
            raise ValueError(f"cached episode {key} exceeds runtime_seconds")
        timings[key] = val
    if timings:
        total_comp = sum(timings.values())
        if abs(total_comp - runtime_s) > 1e-9 * max(1.0, runtime_s):
            raise ValueError("cached episode timing components do not reconcile with runtime_seconds")

    trace_bytes = trace_path.read_bytes()
    best_json_bytes = best_json_path.read_bytes()
    if not manifest.get("trace_sha256") or sha256_bytes(trace_bytes) != manifest["trace_sha256"]:
        raise ValueError("cached trace.json checksum mismatch or unbound")
    if not manifest.get("best_json_sha256") or sha256_bytes(best_json_bytes) != manifest["best_json_sha256"]:
        raise ValueError("cached best.json checksum mismatch or unbound")

    trace = json.loads(trace_bytes.decode("utf-8"), parse_constant=_reject_json_constant)
    if not isinstance(trace, list) or not trace or not all(isinstance(r, dict) for r in trace):
        raise ValueError("cached episode trace is empty or malformed")
    is_simp_trace = "soft_fem_calls" in trace[0] or "binary_fem_calls" in trace[0]
    if "fem_calls" in trace[0]:
        trace_calls = sum(int(r.get("fem_calls", 0)) for r in trace)
        if any(int(r.get("fem_calls", 0)) < 0 for r in trace):
            raise ValueError("negative fem_calls in trace")
    elif is_simp_trace:
        trace_calls = sum(int(r.get("soft_fem_calls", 0)) + int(r.get("binary_fem_calls", 0)) for r in trace)
        if any(int(r.get("soft_fem_calls", 0)) < 0 or int(r.get("binary_fem_calls", 0)) < 0 for r in trace):
            raise ValueError("negative FEM call count in SIMP trace")
    else:
        raise ValueError("cached trace entries lack FEM call counters")
    for row in trace:
        for tkey in (
            "seconds",
            "fem_seconds",
            "worker_seconds",
            "compliance",
            "binary_compliance",
            "soft_compliance",
        ):
            if tkey in row and row[tkey] is not None:
                _finite_nonneg(row[tkey], tkey)
    if trace_calls != int(manifest["fem_calls"]):
        raise ValueError("cached trace fem_calls sum does not match manifest")

    is_simp = manifest.get("strategy") == "general_simp" or is_simp_trace
    rt_tol = 1e-12 * max(1.0, runtime_s)
    if is_simp:
        if any("worker_seconds" in row or "fem_seconds" in row for row in trace):
            raise ValueError("cached SIMP trace contains unexpected worker/fem timing fields")
        if sum(float(row["seconds"]) for row in trace if "seconds" in row) > runtime_s + rt_tol:
            raise ValueError("cached SIMP trace step seconds exceed runtime_seconds")
    else:
        for row in trace:
            if "seconds" in row:
                s_val = float(row["seconds"])
                w_val = float(row.get("worker_seconds", 0.0))
                f_val = float(row.get("fem_seconds", 0.0))
                step_tol = 1e-12 * max(1.0, s_val)
                if w_val > s_val or f_val > s_val or w_val + f_val > s_val + step_tol:
                    raise ValueError("cached trace worker_seconds + fem_seconds exceeds step seconds")
        total_lb = sum(
            float(row["seconds"])
            if "seconds" in row
            else (float(row.get("worker_seconds", 0.0)) + float(row.get("fem_seconds", 0.0)))
            for row in trace
        )
        if total_lb > runtime_s + rt_tol:
            raise ValueError("cached trace step seconds exceed runtime_seconds")

    if timings:
        tol = 1e-9 * max(1.0, runtime_s)
        if is_simp:
            if timings["worker_seconds_sum"] != 0.0:
                raise ValueError("cached SIMP manifest worker_seconds_sum must be zero")
            if not all("seconds" in row for row in trace):
                raise ValueError("cached SIMP trace missing per-step seconds")
            trace_step_sum = sum(float(row["seconds"]) for row in trace)
            if abs(timings["fem_seconds_sum"] - trace_step_sum) > tol:
                raise ValueError("cached SIMP fem_seconds_sum disagrees with trace seconds")
        else:
            if not all("worker_seconds" in row and "fem_seconds" in row for row in trace):
                raise ValueError("cached trace missing worker_seconds or fem_seconds")
            trace_worker_sum = sum(float(row["worker_seconds"]) for row in trace)
            trace_fem_sum = sum(float(row["fem_seconds"]) for row in trace)
            if abs(timings["worker_seconds_sum"] - trace_worker_sum) > tol:
                raise ValueError("cached manifest worker_seconds_sum disagrees with trace")
            if abs(timings["fem_seconds_sum"] - trace_fem_sum) > tol:
                raise ValueError("cached manifest fem_seconds_sum disagrees with trace")

    best_row = json.loads(best_json_bytes.decode("utf-8"), parse_constant=_reject_json_constant)
    if not isinstance(best_row, dict):
        raise ValueError("cached best.json is malformed")
    b_comp = _finite_nonneg(best_row.get("compliance"), "best.json compliance")
    if manifest.get("search_compliance_r1") is not None:
        m_comp = _finite_nonneg(manifest["search_compliance_r1"], "search_compliance_r1")
        if abs(b_comp - m_comp) > 1e-12:
            raise ValueError("cached best.json compliance does not match manifest")

    simp_summary_path = ep_dir / "summary.json"
    requires_simp_summary = (
        is_simp
        or manifest.get("simp_summary_sha256") is not None
        or simp_summary_path.is_file()
    )
    if requires_simp_summary:
        if not simp_summary_path.is_file() or not manifest.get("simp_summary_sha256"):
            raise ValueError("cached SIMP summary.json missing or unbound in manifest")
        simp_bytes = simp_summary_path.read_bytes()
        if sha256_bytes(simp_bytes) != manifest["simp_summary_sha256"]:
            raise ValueError("cached summary.json checksum mismatch")
        simp_summary = json.loads(simp_bytes.decode("utf-8"), parse_constant=_reject_json_constant)
        if int(simp_summary.get("total_fem_calls", -1)) != int(manifest["fem_calls"]):
            raise ValueError("cached SIMP summary total_fem_calls mismatch")
        if isinstance(simp_summary.get("best"), dict) and "compliance" in simp_summary["best"]:
            s_comp = _finite_nonneg(simp_summary["best"]["compliance"], "SIMP summary best compliance")
            if abs(s_comp - b_comp) > 1e-12:
                raise ValueError("cached SIMP summary compliance does not match best.json")

    with np.load(best_npz_path, allow_pickle=False) as arc:
        if "mask" not in arc:
            raise ValueError("cached best.npz missing mask")
        mask_sha = sha256_bytes(np.asarray(arc["mask"], dtype=bool).tobytes())
    if mask_sha != manifest.get("winner_mask_sha256"):
        raise ValueError("cached best.npz mask checksum mismatch")
    return manifest
