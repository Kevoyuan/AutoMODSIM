"""Non-LLM outer-loop algorithm discovery baselines (evolution & random search)
over an expressive, BC-agnostic algorithm genome that compiles to standalone Python.
"""

import argparse
from collections import deque
from inspect import getsource
import json
from pathlib import Path
import re
import sys

import numpy as np

from .baselines import _can_remove, _connected_projection, _face_graph, _grow_connected

PRIOR_FAMILIES = (
    "uniform_center",
    "pad_distance",
    "arch_bridge",
    "cantilever_taper",
    "strut_tie",
    "bbox_shell",
)
FILTER_MODES = ("isotropic", "anisotropic_x", "anisotropic_y", "gaussian_hybrid")
STAGNATION_MODES = ("rank_poll", "offset_scan", "jitter_restart")

DEFAULT_GENOME = {
    "prior_family": "pad_distance",
    "prior_strength": 1.0,
    "filter_mode": "isotropic",
    "filter_radius": 1.5,
    "symmetrize": False,
    "init_swap_frac": 0.04,
    "decay_rate": 0.65,
    "stagnation_mode": "rank_poll",
}


def sample_random_genome(rng: np.random.Generator) -> dict:
    return {
        "prior_family": str(rng.choice(PRIOR_FAMILIES)),
        "prior_strength": round(float(rng.uniform(0.3, 2.4)), 3),
        "filter_mode": str(rng.choice(FILTER_MODES)),
        "filter_radius": round(float(rng.uniform(1.1, 2.2)), 3),
        "symmetrize": bool(rng.integers(0, 2)),
        "init_swap_frac": round(float(rng.uniform(0.015, 0.075)), 4),
        "decay_rate": round(float(rng.uniform(0.50, 0.88)), 3),
        "stagnation_mode": str(rng.choice(STAGNATION_MODES)),
    }


def mutate_genome(parent: dict, rng: np.random.Generator, n_mutations: int = 2) -> dict:
    child = dict(parent)
    keys = [
        "prior_family",
        "prior_strength",
        "filter_mode",
        "filter_radius",
        "symmetrize",
        "init_swap_frac",
        "decay_rate",
        "stagnation_mode",
    ]
    chosen = rng.choice(keys, size=min(len(keys), max(1, n_mutations)), replace=False)
    for k in chosen:
        if k == "prior_family":
            opts = [p for p in PRIOR_FAMILIES if p != child[k]]
            child[k] = str(rng.choice(opts))
        elif k == "prior_strength":
            child[k] = round(float(np.clip(child[k] + rng.normal(0.0, 0.45), 0.25, 2.5)), 3)
        elif k == "filter_mode":
            opts = [m for m in FILTER_MODES if m != child[k]]
            child[k] = str(rng.choice(opts))
        elif k == "filter_radius":
            child[k] = round(float(np.clip(child[k] + rng.normal(0.0, 0.30), 1.0, 2.2)), 3)
        elif k == "symmetrize":
            child[k] = not bool(child[k])
        elif k == "init_swap_frac":
            child[k] = round(float(np.clip(child[k] + rng.normal(0.0, 0.015), 0.012, 0.08)), 4)
        elif k == "decay_rate":
            child[k] = round(float(np.clip(child[k] + rng.normal(0.0, 0.12), 0.45, 0.92)), 3)
        elif k == "stagnation_mode":
            opts = [s for s in STAGNATION_MODES if s != child[k]]
            child[k] = str(rng.choice(opts))
    return child


def _build_prior(domain, pads, problem, genome, rng):
    shape = domain.shape
    ndim = domain.ndim
    coords = np.indices(shape, dtype=float)
    norm = [
        (coords[ax] + 0.5) / max(1, shape[ax]) for ax in range(ndim)
    ]
    x_norm = norm[0]
    y_norm = norm[1]
    z_norm = norm[2] if ndim == 3 else np.full_like(x_norm, 0.5)
    fam = genome["prior_family"]
    strength = float(genome["prior_strength"])

    base = np.ones(shape, dtype=float)
    if fam == "uniform_center":
        field = base
    elif fam == "pad_distance":
        d_pad = distance_transform_edt(~pads)
        field = np.exp(-0.45 * d_pad) + 0.15 * (1.0 - np.abs(2.0 * y_norm - 1.0))
    elif fam == "arch_bridge":
        # Arch curve connecting bottom corners (x=0,1; y=0) through top center (x=0.5; y=1)
        arch_y = 4.0 * x_norm * (1.0 - x_norm) * 0.85 + 0.10
        dist_arch = np.abs(y_norm - arch_y)
        bottom_tie = np.exp(-8.0 * (y_norm ** 2))
        z_center = np.exp(-2.0 * ((2.0 * z_norm - 1.0) ** 2))
        field = np.maximum(np.exp(-10.0 * (dist_arch ** 2)), 0.85 * bottom_tie) * (0.6 + 0.4 * z_center)
    elif fam == "cantilever_taper":
        flange = (2.0 * y_norm - 1.0) ** 2
        taper = 1.0 - 0.35 * x_norm
        field = (0.3 + flange) * taper
    elif fam == "strut_tie":
        # Connect centroids of distinct pad components with direct strut corridors
        labeled, ncomp = label(pads)
        centroids = []
        for cid in range(1, ncomp + 1):
            pts = np.argwhere(labeled == cid)
            if len(pts):
                centroids.append(pts.mean(axis=0))
        if len(centroids) >= 2:
            field = np.zeros(shape, dtype=float)
            grid_pts = np.stack(coords, axis=-1)
            for i in range(len(centroids)):
                for j in range(i + 1, len(centroids)):
                    a, b = centroids[i], centroids[j]
                    ab = b - a
                    ab2 = float(np.dot(ab, ab))
                    if ab2 < 1e-9:
                        continue
                    t = np.clip(np.sum((grid_pts - a) * ab, axis=-1) / ab2, 0.0, 1.0)
                    proj = a + t[..., None] * ab
                    d2 = np.sum((grid_pts - proj) ** 2, axis=-1)
                    field = np.maximum(field, np.exp(-0.55 * d2))
        else:
            field = np.exp(-0.4 * distance_transform_edt(~pads))
    elif fam == "bbox_shell":
        # Prefer structural envelope faces along domain boundary
        eroded = domain.copy()
        for ax in range(ndim):
            sl0 = [slice(None)] * ndim
            sl1 = [slice(None)] * ndim
            sl0[ax] = 0
            sl1[ax] = shape[ax] - 1
            eroded[tuple(sl0)] = False
            eroded[tuple(sl1)] = False
        shell = domain & ~eroded
        field = np.where(shell, 1.0, 0.25)
    else:
        field = base

    priority = convolve(domain.astype(float), np.ones((3,) * ndim), mode="constant") * 0.05
    priority = priority + strength * field + 0.02 * rng.random(shape)
    return np.where(domain, priority, -1e9)


def _filter_kernel(ndim, mode, radius):
    r_int = max(1, int(np.floor(radius)))
    offsets = np.indices((2 * r_int + 1,) * ndim) - r_int
    weights = np.ones((ndim,), dtype=float)
    if mode == "anisotropic_x":
        weights[0] = 0.65
        weights[1:] = 1.25
    elif mode == "anisotropic_y":
        weights[1] = 0.65
        weights[0] = 1.25
    scaled = offsets * weights.reshape((ndim,) + (1,) * ndim)
    distances = np.sqrt(np.sum(scaled ** 2, axis=0))
    return np.maximum(0.0, radius - distances)


def _genome_propose_template(request, genome):
    domain = np.asarray(request["domain"], dtype=bool)
    pads = np.asarray(request["pads"], dtype=bool) & domain
    target = int(request["target"])
    step = int(request["step"])
    best = request["best"]
    problem = request.get("problem", {})
    graph = _face_graph(domain)
    rng = np.random.default_rng([request["seed"], step])

    if best is None or best.get("energy") is None or step == 0:
        priority = _build_prior(domain, pads, problem, genome, rng)
        mask = _connected_projection(domain, pads, target, priority, graph)
        return {"mask": mask.astype(int).tolist(), "params": [step]}

    mask = np.array(best["mask"], dtype=bool)
    energy = np.asarray(best["energy"], dtype=float)
    if genome["symmetrize"]:
        for ax in range(1, domain.ndim):
            if (
                np.array_equal(domain, np.flip(domain, axis=ax))
                and np.array_equal(pads, np.flip(pads, axis=ax))
                and np.array_equal(mask, np.flip(mask, axis=ax))
            ):
                energy = 0.5 * (energy + np.flip(energy, axis=ax))

    kernel = _filter_kernel(domain.ndim, genome["filter_mode"], genome["filter_radius"])
    num = convolve(np.where(mask, energy, 0.0), kernel, mode="constant")
    den = np.maximum(convolve(domain.astype(float), kernel, mode="constant"), 1e-12)
    if genome["filter_mode"] == "gaussian_hybrid":
        g_num = gaussian_filter(np.where(mask, energy, 0.0), sigma=0.75, mode="nearest")
        g_den = np.maximum(gaussian_filter(domain.astype(float), sigma=0.75, mode="nearest"), 1e-12)
        sensitivity = (0.6 * (num / den) + 0.4 * (g_num / g_den)).ravel()
    else:
        sensitivity = (num / den).ravel()

    last_step = int(best["params"][0]) if isinstance(best.get("params"), list) and best["params"] else 0
    stagnation = max(0, step - last_step - 1)
    max_swaps = max(1, int(target * float(genome["init_swap_frac"]) + 1e-12))
    swap_count = max(1, int(round(max_swaps * (float(genome["decay_rate"]) ** min(stagnation, 6)))))
    if genome["stagnation_mode"] == "jitter_restart" and stagnation >= 4:
        sensitivity = sensitivity * (1.0 + 0.15 * rng.normal(size=sensitivity.size))

    solid = mask.ravel()
    removed, added = set(), set()
    for s_idx in range(swap_count):
        frontier = {
            i for cell in np.flatnonzero(solid) for i in graph[cell]
            if not solid[i] and i not in removed
        }
        if not frontier:
            break
        removable = [i for i in np.flatnonzero(solid & ~pads.ravel()) if i not in added]
        removable.sort(key=lambda i: (sensitivity[i], i))
        ranked_voids = sorted(frontier, key=lambda i: (-sensitivity[i], i))
        if genome["stagnation_mode"] == "offset_scan" and stagnation >= 1 and len(ranked_voids) > 1:
            shift = (stagnation + s_idx) % len(ranked_voids)
            ranked_voids = ranked_voids[shift:] + ranked_voids[:shift]
        alternative = max(0, stagnation - 2) if genome["stagnation_mode"] == "rank_poll" else 0
        width = min(len(ranked_voids), 4)
        removal_rank, addition_rank = divmod(alternative, max(1, width))
        pair = None
        for cell in removable:
            if not _can_remove(solid, graph, cell):
                continue
            choices = [
                i for i in ranked_voids if any(solid[j] and j != cell for j in graph[i])
            ]
            if not choices:
                continue
            pair = cell, choices[min(addition_rank, len(choices) - 1)]
            if removal_rank == 0:
                break
            removal_rank -= 1
        if pair is None:
            break
        cell, new = pair
        solid[cell] = False
        solid[new] = True
        removed.add(cell)
        added.add(new)
    return {"mask": mask.astype(int).tolist(), "params": [step]}


def render_candidate_source(genome: dict) -> str:
    """Compile an algorithm genome into a standalone, toporesearch-free design.py."""
    clean = {k: genome[k] for k in DEFAULT_GENOME}
    header = (
        f"# GENOME: {json.dumps(clean, sort_keys=True)}\n"
        "from collections import deque\n"
        "import numpy as np\n"
        "from scipy.ndimage import convolve, distance_transform_edt, gaussian_filter, label\n\n"
        f"GENOME = {clean!r}\n\n"
    )
    body = "\n\n".join(
        getsource(fn)
        for fn in (
            _face_graph,
            _can_remove,
            _grow_connected,
            _connected_projection,
            _build_prior,
            _filter_kernel,
            _genome_propose_template,
        )
    )
    footer = "\n\ndef propose_design(request):\n    return _genome_propose_template(request, GENOME)\n"
    return header + body + footer


def _extract_genome(source_text: str):
    m = re.search(r"^#\s*GENOME:\s*(\{.*\})$", source_text, flags=re.MULTILINE)
    if not m:
        return None
    try:
        data = json.loads(m.group(1))
        return {k: data[k] for k in DEFAULT_GENOME}
    except (ValueError, KeyError):
        return None


def main(argv=None):
    parser = argparse.ArgumentParser(prog="toporesearch.outer_baselines")
    parser.add_argument("--mode", choices=("evolution", "random_search"), required=True)
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args(argv)

    workspace = Path.cwd()
    history = json.loads((workspace / "history.json").read_text())
    current_src = (workspace / "design.py").read_text()
    round_idx = len(history)
    rng = np.random.default_rng([args.seed, round_idx])

    seen_genomes = set()
    parent_genome = _extract_genome(current_src) or dict(DEFAULT_GENOME)
    best_kept_score = None
    for row in history:
        if row.get("decision") == "keep" and row.get("score") is not None:
            if best_kept_score is None or row["score"] < best_kept_score:
                best_kept_score = row["score"]
        hyp = row.get("hypothesis", "")
        gm = re.search(r"GENOME=(\{.*\})", hyp)
        if gm:
            seen_genomes.add(gm.group(1))

    candidate = None
    for attempt in range(32):
        if args.mode == "random_search":
            trial = sample_random_genome(rng)
        else:
            # First edit from Reference BESO explores a broad mutation; later edits focus search
            n_mut = 3 if (round_idx <= 1 or len(history) >= 2 and history[-1]["decision"] == "discard") else 2
            trial = mutate_genome(parent_genome, rng, n_mutations=n_mut)
        key = json.dumps({k: trial[k] for k in DEFAULT_GENOME}, sort_keys=True)
        if key not in seen_genomes or attempt == 31:
            candidate = trial
            break

    source = render_candidate_source(candidate)
    genome_json = json.dumps(candidate, sort_keys=True)
    hypothesis = (
        f"[{args.mode} round {round_idx}, seed={args.seed}] Test algorithm genome GENOME={genome_json} "
        f"(incumbent_score={best_kept_score})."
    )
    (workspace / "design.py").write_text(source)
    (workspace / "hypothesis.md").write_text(hypothesis + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
