"""Inference-only OAT (NeurIPS 2025) integration with independent FEM.

Third-party model code is loaded from a separately checked-out upstream revision.
Only official safetensors checkpoints are downloaded; no training or synthetic
weight fallback is performed. This is a 2D neural generator, followed by
explicit 3D voxel extrusion and volumetric FEM, not native 3D neural generation.
"""
import argparse
from dataclasses import asdict, replace
import hashlib
import heapq
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.ndimage import label

from .engine import save
from .fem import evaluate
from .problems import CASES, validate

UPSTREAM = "https://github.com/ahnobari/OptimizeAnyTopology"
UPSTREAM_SHA = "dc5e817497eb7d5517f93b7c79ea463ab2761082"
AE_ID = "OpenTO/NFAE"
LDM_ID = "OpenTO/LDM"
CASE_2D = replace(CASES["cantilever_2d"], fraction=0.65)
CASE_3D = replace(CASES["cantilever_3d"], shape=(*CASE_2D.shape, 3), fraction=CASE_2D.fraction)


def condition_spec(problem, scale=4):
    """OAT's two global conditions and two sets of normalized nodal records.

    Use a finer condition/decoder grid of the same aspect ratio. Forces are
    normalized to a unit resultant; the independent FEM uses the physical load.
    """
    if len(problem.shape) != 2 or not problem.domain().all() or scale < 1:
        raise ValueError("expected rectangular 2D problem and positive grid scale")
    nx, ny = (n * scale for n in problem.shape)
    m = max(nx, ny)
    y = np.arange(ny + 1, dtype=float)
    weights = np.ones(ny + 1) / ny
    weights[[0, -1]] *= 0.5
    support = np.column_stack((np.zeros_like(y), y / m, np.ones_like(y), np.ones_like(y)))
    loads = np.column_stack((np.full_like(y, nx / m), y / m, np.zeros_like(y), -weights))
    return dict(width=nx, height=ny, aspect=[nx / m, ny / m],
                volume_fraction=problem.fraction,
                support=support.tolist(), loads=loads.tolist())


def align_density(image, problem, scale):
    """Upstream renderer is [row y, column x]; solver uses [x, y]."""
    image = np.asarray(image, dtype=float)
    nx, ny = problem.shape
    if image.shape != (ny * scale, nx * scale) or not np.isfinite(image).all():
        raise ValueError("unexpected or nonfinite decoded density field")
    return image.reshape(ny, scale, nx, scale).mean(axis=(1, 3)).T


def connected_projection(problem, density):
    """Explicit deterministic post-processing, not the raw model prediction.

    Keep both pads, connect them with a density-weighted shortest path, then
    grow a face-connected set by density priority up to the exact cell budget.
    """
    density = np.asarray(density, dtype=float)
    domain, pads = problem.domain(), problem.pads()
    if (domain.ndim != 2 or density.shape != domain.shape or
            not np.isfinite(density).all() or not domain.all()):
        raise ValueError("expected finite rectangular 2D density")
    target = int(domain.sum() * problem.fraction)
    nx, ny = domain.shape
    if target < int(pads.sum()) + max(0, nx - 2) or target > domain.sum():
        raise ValueError("infeasible discrete volume budget")
    lo, hi = float(density.min()), float(density.max())
    priority = (density - lo) / max(hi - lo, 1e-12)

    def neighbors(p):
        x, y = p
        for a, b in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if 0 <= a < nx and 0 <= b < ny:
                yield a, b

    dist, parent, queue = {}, {}, []
    for y in range(ny):
        p = (0, y)
        dist[p] = 0.0
        heapq.heappush(queue, (0.0, p))
    end = None
    while queue:
        cost, p = heapq.heappop(queue)
        if cost != dist[p]:
            continue
        if p[0] == nx - 1:
            end = p
            break
        for q in neighbors(p):
            new = cost + 1.01 - priority[q]
            if new < dist.get(q, float("inf")):
                dist[q], parent[q] = new, p
                heapq.heappush(queue, (new, q))
    mask = pads.copy()
    if end is None:
        raise ValueError("no connecting path")
    while end in parent:
        mask[end] = True
        end = parent[end]
    count = int(mask.sum())
    if count > target:
        # A density-preferred route can detour beyond the material budget.
        # Every straight axial row is a minimum-cell connecting path.
        y = min(range(ny), key=lambda j: (-float(priority[1:-1, j].sum()), j))
        mask = pads.copy()
        mask[:, y] = True
        count = int(mask.sum())
        if count > target:
            raise ValueError("volume cap cannot accommodate required connected pads")
    while count < target:
        frontier = {q for p in zip(*np.where(mask)) for q in neighbors(p) if not mask[q]}
        if not frontier:
            raise ValueError("no connected growth frontier")
        q = min(frontier, key=lambda p: (-priority[p], p))
        mask[q] = True
        count += 1
    return validate(problem, mask)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint(repo_id, revision=None):
    """Resolve and record the precise revision; disallow pickle checkpoints."""
    from huggingface_hub import HfApi, snapshot_download
    info = HfApi().model_info(repo_id, revision=revision, token=False)
    resolved = info.sha
    if not resolved:
        raise RuntimeError(f"could not resolve checkpoint revision for {repo_id}")
    path = Path(snapshot_download(repo_id, revision=resolved, token=False,
                                 allow_patterns=["*.json", "*.safetensors"]))
    weights = sorted(path.rglob("*.safetensors"))
    if not weights or not (path / "config.json").is_file():
        raise RuntimeError(f"{repo_id} has no supported safetensors/config snapshot")
    return path, dict(repo_id=repo_id, revision=resolved,
                      files={str(p.relative_to(path)): sha256_file(p) for p in weights})


def load_models(upstream, ae_revision=None, ldm_revision=None):
    """Load real upstream models with strict state-dict matching."""
    root = Path(upstream).resolve()
    actual = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                     text=True).strip()
    if actual != UPSTREAM_SHA:
        raise ValueError(f"expected upstream commit {UPSTREAM_SHA}, got {actual}")
    if subprocess.check_output(["git", "-C", str(root), "status", "--porcelain"],
                               text=True).strip():
        raise ValueError("upstream checkout must be clean")
    sys.path.insert(0, str(root))
    from OAT.Models import NFAE, CTOPUNet
    from OAT.Pipelines import OATPipeline, DDIMPipeline

    ae_path, ae_meta = checkpoint(AE_ID, ae_revision)
    ldm_path, ldm_meta = checkpoint(LDM_ID, ldm_revision)
    ae = NFAE.from_pretrained(str(ae_path), strict=True).to("cpu").eval()
    ldm, loading = CTOPUNet.from_pretrained(
        str(ldm_path), use_safetensors=True, output_loading_info=True,
        low_cpu_mem_usage=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if loading.get(key):
            raise RuntimeError(f"diffusion checkpoint mismatch: {key}: {loading[key]}")
    ldm = ldm.to("cpu").eval()
    ae.requires_grad_(False)
    ldm.requires_grad_(False)
    meta = dict(upstream=UPSTREAM, upstream_sha=actual, autoencoder=ae_meta,
                diffusion=ldm_meta, device="cpu",
                autoencoder_parameters=sum(p.numel() for p in ae.parameters()),
                diffusion_parameters=sum(p.numel() for p in ldm.parameters()))
    return OATPipeline(DDIM=DDIMPipeline(), diffusion_model=ldm, nfae=ae), meta


def sample_oat(pipeline, spec, seed, steps, guidance):
    import torch
    from OAT.DataUtils._utils import BatchDict, get_full_grid_cell
    coord, cell = get_full_grid_cell((spec["height"], spec["width"]))
    grid = BatchDict(gt_coord=[coord.unsqueeze(0)], gt_cell=[cell.unsqueeze(0)])
    bc = torch.tensor(spec["support"], dtype=torch.float32)
    load = torch.tensor(spec["loads"], dtype=torch.float32)
    conditions = BatchDict(
        Cs=[torch.tensor([spec["aspect"]], dtype=torch.float32),
            torch.tensor([[spec["volume_fraction"]]], dtype=torch.float32)],
        BCs=[bc, load],
        BC_Batch=[torch.zeros(len(bc), dtype=torch.long),
                  torch.zeros(len(load), dtype=torch.long)],
    )
    with torch.inference_mode():
        prediction, _ = pipeline.inference(
            neural_field_inputs=grid, conditions=conditions,
            random_seed=seed, n_samples=1, num_sampling_steps=steps,
            classifier_free_guidance=guidance, ddpm=False,
            clamp_latents=False, remap_latents=False, verbose=False,
        )
    decoded = prediction[0][0].detach().float().cpu().numpy()
    if decoded.shape != (1, 1, spec["height"], spec["width"]):
        raise ValueError(f"unexpected OAT decoder output {decoded.shape}")
    return decoded[0, 0]


def score_density(out, problem, density, *, physicsnemo_check=False):
    """Identical post-processing and evaluation for neural and non-neural fields."""
    out.mkdir()
    np.save(out / "aligned_density.npy", density)
    mask = connected_projection(problem, density)
    np.save(out / "projected_mask.npy", mask)
    # This is a 3D reconstruction of a 2D design, evaluated with the 3D solver.
    mask3 = np.repeat(mask[..., None], CASE_3D.shape[2], axis=2)
    m2, f2 = evaluate(problem, mask)
    m3, f3 = evaluate(CASE_3D, mask3)
    np.savez_compressed(out / "fem_2d.npz", **f2)
    np.savez_compressed(out / "fem_3d.npz", **f3)
    result = dict(projected_cells=int(mask.sum()), projection="connected_density_rank",
                  fem_calls=2, fem_2d=m2, fem_3d=m3)
    if physicsnemo_check:
        from .optional import mesh_measure
        measured = mesh_measure(f3["points"], f3["cells"])
        if not np.isclose(measured, m3["volume_mm3"]):
            raise RuntimeError("PhysicsNeMo mesh volume disagrees with FEM mesh")
        result["physicsnemo_mesh_volume_mm3"] = measured
    save(out / "metrics.json", result)
    return result


def run(out, upstream, *, seed=11, samples=1, steps=5, scale=4, guidance=1.0,
        ae_revision=None, ldm_revision=None, threads=2, physicsnemo_check=False):
    import torch
    if (min(samples, steps, scale, threads) < 1 or seed < 0 or steps > 1000
            or not np.isfinite(guidance) or guidance < 0):
        raise ValueError("invalid inference parameters")
    torch.set_num_threads(threads)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    spec = condition_spec(CASE_2D, scale)
    save(out / "conditions.json", spec)
    started = time.monotonic()
    pipeline, provenance = load_models(upstream, ae_revision, ldm_revision)
    save(out / "config.json", dict(
        provenance=provenance, model_load_seconds=time.monotonic() - started,
        seed=seed, samples=samples, steps=steps, guidance=guidance,
        scale=scale, torch=torch.__version__, problem_2d=asdict(CASE_2D),
        problem_3d=asdict(CASE_3D), physicsnemo_check=physicsnemo_check,
        output_representation="2D generated density, projected and extruded into 3D",
    ))
    results = []
    for i in range(samples):
        before = time.monotonic()
        raw = sample_oat(pipeline, spec, seed + i, steps, guidance)
        elapsed = time.monotonic() - before
        np.save(out / f"raw_{i:03d}.npy", raw)
        density = align_density(raw, CASE_2D, scale)
        metrics = score_density(out / f"neural_{i:03d}", CASE_2D, density,
                                physicsnemo_check=physicsnemo_check)
        results.append(dict(kind="pretrained_oat", seed=seed + i,
                            inference_seconds=elapsed, **metrics))
        # Persist partial evidence even if a later candidate fails.
        save(out / "results.json", results)
    # Same deterministic repair, same geometry budget and same FEM evaluator.
    for i in range(samples):
        density = np.random.default_rng(seed + i).random(CASE_2D.shape)
        metrics = score_density(out / f"random_{i:03d}", CASE_2D, density,
                                physicsnemo_check=physicsnemo_check)
        results.append(dict(kind="random_density_baseline", seed=seed + i, **metrics))
        save(out / "results.json", results)
    return dict(checkpoints=provenance, results=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--guidance", type=float, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--ae-revision")
    parser.add_argument("--ldm-revision")
    parser.add_argument("--physicsnemo-check", action="store_true")
    args = parser.parse_args()
    result = run(args.out, args.upstream, seed=args.seed, samples=args.samples,
                 steps=args.steps, scale=args.scale, guidance=args.guidance,
                 threads=args.threads, ae_revision=args.ae_revision,
                 ldm_revision=args.ldm_revision, physicsnemo_check=args.physicsnemo_check)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
