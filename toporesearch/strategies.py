"""Proposal operators. Only the controller runs physics and assigns scores."""

import numpy as np
from scipy.ndimage import convolve


def sphere_sdf(points, center, radius):
    return np.linalg.norm(points - center, axis=-1) - radius


def generate(req, params):
    domain = np.asarray(req["domain"], bool)
    pads = np.asarray(req["pads"], bool)
    axes = np.indices(domain.shape, dtype=float)
    x, y = [(coord + 0.5) / size * 2 - 1 for coord, size in zip(axes, domain.shape)][:2]
    # Rank material for two flanges, a connecting web and root reinforcement.
    if domain.ndim == 3:
        z = (axes[2] + 0.5) / domain.shape[2] * 2 - 1
    else:
        z = np.sin((x + 1) * np.pi * 2)
    flange, taper, web = params
    priority = np.maximum(flange * abs(y), web * (1 - abs(z))) - taper * x
    open_cells = np.flatnonzero(domain & ~pads)
    count = req["target"] - pads.sum()
    order = np.argsort(-priority.ravel()[open_cells], kind="stable")
    mask = pads.copy()
    mask.ravel()[open_cells[order[:count]]] = True
    return mask


def next_candidate(req, method):
    k, seed = req["step"], req["seed"]
    rng = np.random.default_rng([seed, k])
    params = np.array([0.75, 0.10, 0.65])
    best = req["best"]
    if method == "random" or (method == "hybrid" and (k < 2 or not best)):
        params = rng.uniform([0.15, -0.2, 0.2], [1.4, 0.5, 1.3])
    elif k and method == "numerical":
        if best:
            params = np.array(best["params"])
        axis = ((k - 1) // 2) % 3
        params[axis] += (1 if k % 2 else -1) * 0.35 / (1 + (k - 1) // 6)
    mask = generate(req, params)
    if method == "hybrid" and k >= 2 and best:
        # Swap lightly loaded material for voids adjacent to high-energy cells.
        mask = np.asarray(best["mask"], bool)
        energy = np.asarray(best["energy"])
        kernel = np.ones((3,) * mask.ndim)
        neighbors = convolve(mask.astype(float), kernel, mode="constant")
        nearby = convolve(energy, kernel, mode="constant") / np.maximum(1, neighbors)
        remove = np.flatnonzero(mask & ~np.asarray(req["pads"], bool))
        add = np.flatnonzero(~mask & np.asarray(req["domain"], bool) & (neighbors > 0))
        count = min(k, len(remove), len(add))
        mask.flat[remove[np.argsort(energy.flat[remove], kind="stable")[:count]]] = (
            False
        )
        mask.flat[add[np.argsort(-nearby.flat[add], kind="stable")[:count]]] = True
    return {"mask": mask.astype(int).tolist(), "params": params.tolist()}


def subtract_sdf(solid, cavity):
    """Negative-inside SDF set difference sampled on a common grid."""
    return np.maximum(solid, -cavity)
