"""Controlled ablation study dissecting Phase 6 into AI prior, reference BESO,
anisotropic/symmetry denoising, and adaptive scheduling components.
"""

from dataclasses import asdict
import hashlib
from pathlib import Path
import time

import numpy as np

from .baselines import REFERENCE_BESO_SOURCE, reference_beso_propose
from .fem import evaluate
from .problems import validate
from .strategies import generate

ROOT = Path(__file__).resolve().parents[1]
PHASE6_SRC = (ROOT / "results" / "phase6-load-aware" / "run1" / "accepted.py").read_text()


def _compile_propose(source: str, label: str = "ablation_strategy"):
    ns = {}
    exec(compile(source, label, "exec"), ns)
    return ns["propose_design"]


def _load_phase6_namespace():
    ns = {}
    exec(compile(PHASE6_SRC, "phase6_accepted.py", "exec"), ns)
    return ns


def random_prior_propose(request):
    """Randomly sample flange, taper, and web weights over the domain (no prior, no BESO)."""
    rng = np.random.default_rng([request["seed"], request["step"]])
    params = rng.uniform([0.15, -0.2, 0.2], [1.4, 0.5, 1.3])
    mask = generate(request, params)
    return {"mask": mask.astype(int).tolist(), "params": params.tolist()}


def ai_prior_only_propose(request):
    """Step 0 uses Phase 6's load-aware prior; subsequent steps perturb prior weights without BESO."""
    p6 = _load_phase6_namespace()
    domain = np.asarray(request["domain"], dtype=bool)
    pads = np.asarray(request["pads"], dtype=bool) & domain
    target = int(request["target"])
    step = int(request["step"])
    problem = request.get("problem", {})

    priority = p6["_prior_field"](domain, pads, problem)
    if step > 0:
        # Perturb the spatial priority field smoothly without using FEM energy feedback
        rng = np.random.default_rng([request["seed"], step])
        nx = domain.shape[0]
        x_coords = np.arange(nx, dtype=np.float64) / max(1, nx - 1)
        taper_delta = float(rng.uniform(-0.25, 0.25))
        taper_mod = (1.0 + taper_delta * x_coords).reshape((nx,) + (1,) * (domain.ndim - 1))
        noise = rng.normal(0.0, 0.08, size=domain.shape)
        priority = np.where(domain, priority * taper_mod + noise, -1e9)
    base = p6["_connect_pads"](domain, pads, priority)
    mask = p6["_grow_connected_to_target"](base, domain, priority, target)
    return {"mask": mask.astype(int).tolist(), "params": {"mode": "ai_prior_only", "step": step}}


def ai_prior_plus_ref_beso_propose(request):
    """Step 0 uses Phase 6's load-aware prior; step >= 1 uses standard Reference BESO."""
    best = request.get("best")
    step = int(request["step"])
    if best is None or best.get("energy") is None or step == 0:
        p6 = _load_phase6_namespace()
        domain = np.asarray(request["domain"], dtype=bool)
        pads = np.asarray(request["pads"], dtype=bool) & domain
        target = int(request["target"])
        problem = request.get("problem", {})
        priority = p6["_prior_field"](domain, pads, problem)
        base = p6["_connect_pads"](domain, pads, priority)
        mask = p6["_grow_connected_to_target"](base, domain, priority, target)
        return {"mask": mask.astype(int).tolist(), "params": [step]}
    # Reference BESO reads best["params"][0] as the step of the incumbent
    norm_best = dict(best)
    if isinstance(norm_best.get("params"), dict):
        norm_best["params"] = [int(norm_best["params"].get("step", 0))]
    req_copy = dict(request, best=norm_best)
    return reference_beso_propose(req_copy)


def phase6_iso_no_sym_propose(request):
    """Phase 6 prior + schedule, but with isotropic BESO stencil and symmetry denoising disabled."""
    p6 = _load_phase6_namespace()
    domain = np.asarray(request["domain"], dtype=bool)
    pads = np.asarray(request["pads"], dtype=bool) & domain
    target = int(request["target"])
    step = int(request["step"])
    problem = request.get("problem", {})
    best = request.get("best")

    if best is None or best.get("energy") is None or step == 0:
        priority = p6["_prior_field"](domain, pads, problem)
        base = p6["_connect_pads"](domain, pads, priority)
        mask = p6["_grow_connected_to_target"](base, domain, priority, target)
        return {"mask": mask.astype(int).tolist(), "params": {"mode": "prior", "step": step}}

    from scipy import ndimage

    def iso_sensitivity(best_mask, energy, dom):
        m = best_mask.astype(np.float64)
        e = np.where(best_mask, np.maximum(energy, 0.0), 0.0)
        e_scale = float(np.percentile(e[best_mask], 95)) if np.any(best_mask) else 1.0
        if e_scale <= 1e-18:
            e_scale = float(e.max()) if float(e.max()) > 0 else 1.0
        e_norm = e / e_scale
        sigma = 0.60
        num = ndimage.gaussian_filter(e_norm * m, sigma=sigma, mode="nearest")
        den = ndimage.gaussian_filter(m, sigma=sigma, mode="nearest")
        sens_solid = 0.80 * e_norm + 0.20 * (num / np.maximum(den, 1e-8))
        kernel = p6["_anisotropic_face_kernel"](dom.ndim, axial_w=1.0, trans_w=1.0)
        nb_e = ndimage.convolve(e_norm * m, kernel, mode="constant", cval=0.0)
        nb_c = ndimage.convolve(m, kernel, mode="constant", cval=0.0)
        sens_void = 0.78 * (nb_e / (nb_c + 0.45)) + 0.22 * (num / (den + 0.25))
        return np.where(dom, sens_solid, -1e9), np.where(dom, sens_void, -1e9)

    p6["_beso_sensitivity"] = lambda bm, en, dom, pd, **kw: iso_sensitivity(bm, en, dom)
    best_mask = np.asarray(best["mask"], dtype=bool)
    energy = np.asarray(best["energy"], dtype=np.float64)
    best_params = best.get("params") or {}
    last_best_step = int(best_params.get("step", 0))
    staleness = max(0, (step - 1) - last_best_step)
    base_schedule = [0.032, 0.022, 0.015, 0.010, 0.008]
    base_frac = base_schedule[min(max(step - 1, 0), len(base_schedule) - 1)]
    swap_frac = max(0.008, base_frac * (0.55 ** staleness))
    sigma = max(0.45, 0.60 - 0.05 * staleness)
    mask = p6["_beso_swap"](best_mask, energy, domain, pads, target, swap_frac, sigma, staleness=staleness)
    return {
        "mask": mask.astype(int).tolist(),
        "params": {"mode": "beso_swap", "step": step, "staleness": staleness},
    }


def get_ablation_variants() -> dict:
    """Return ordered mapping of ablation variant name -> callable propose_design(request)."""
    return {
        "random": random_prior_propose,
        "ai_prior_only": ai_prior_only_propose,
        "reference_beso": _compile_propose(REFERENCE_BESO_SOURCE, "reference_beso.py"),
        "ai_prior_plus_ref_beso": ai_prior_plus_ref_beso_propose,
        "phase6_iso_no_sym": phase6_iso_no_sym_propose,
        "full_phase6": _compile_propose(PHASE6_SRC, "full_phase6.py"),
    }


def run_ablation_episode(
    problem,
    propose_fn,
    *,
    fem_budget: int = 100,
    checkpoints=(1, 5, 10, 24, 50, 100),
    audit_checkpoints=(1, 24, 100),
    seed: int = 53,
    refinement: int = 1,
):
    """Run an in-process ablation trajectory and record checkpoint curves + stagnation metrics."""
    domain = problem.domain()
    pads = problem.pads()
    target = int(domain.sum() * problem.fraction)
    pdict = {**asdict(problem), "bc_type": problem.bc_type}
    best = None
    best_mask = None
    fem_calls = 0
    proposals = 0
    invalid_proposals = 0
    seen_masks = set()
    duplicate_proposals = 0
    last_improvement_fem_call = 0
    checkpoint_set = set(checkpoints)
    audit_set = set(audit_checkpoints)
    checkpoint_stats = {}
    checkpoint_masks = {}
    start = time.monotonic()

    max_proposals = 4 * fem_budget
    for step in range(max_proposals):
        if fem_calls >= fem_budget:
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
        resp = propose_fn(req)
        proposals += 1
        try:
            mask = validate(problem, resp["mask"])
        except ValueError:
            invalid_proposals += 1
            continue
        if mask.sum() > target:
            invalid_proposals += 1
            continue
        m_hash = hashlib.sha256(mask.tobytes()).hexdigest()
        if m_hash in seen_masks:
            duplicate_proposals += 1
        seen_masks.add(m_hash)

        try:
            metrics, fields = evaluate(problem, mask, refinement=refinement)
        except ValueError:
            invalid_proposals += 1
            continue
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

        if fem_calls in checkpoint_set:
            checkpoint_stats[str(fem_calls)] = dict(
                best_compliance_r1=best["score"] if best is not None else None,
                winner_mask_sha256=(
                    hashlib.sha256(best_mask.tobytes()).hexdigest()
                    if best_mask is not None
                    else None
                ),
                unique_masks_evaluated=len(seen_masks),
                duplicate_proposals=duplicate_proposals,
                last_improvement_fem_call=last_improvement_fem_call,
            )
        if fem_calls in audit_set and best_mask is not None:
            checkpoint_masks[fem_calls] = best_mask.copy()

    return dict(
        fem_calls=fem_calls,
        proposals=proposals,
        invalid_proposals=invalid_proposals,
        unique_masks_evaluated=len(seen_masks),
        duplicate_proposals=duplicate_proposals,
        last_improvement_fem_call=last_improvement_fem_call,
        runtime_seconds=time.monotonic() - start,
        best_compliance_r1=best["score"] if best is not None else None,
        best_mask=best_mask,
        checkpoints=checkpoint_stats,
        checkpoint_masks=checkpoint_masks,
    )
