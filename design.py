"""Mutable strategy. Return a JSON-compatible binary mask from propose()."""
import numpy as np


def propose(spec, trial, incumbent):
    y, x = np.indices((spec["ny"], spec["nx"]))
    distance = np.abs(y + 0.5 - spec["ny"] / 2)
    # Trial zero is a uniform centered beam. Subsequent trials taper toward the tip.
    slopes = (0.0, 0.5, 1.0, 0.5, 1.5, -0.5)
    slope = slopes[trial % len(slopes)]
    position = 1 - 2 * (x + 0.5) / spec["nx"]
    priority = distance / np.maximum(0.25, 1 + slope * position)
    order = np.argsort(priority.ravel(), kind="stable")
    mask = np.zeros(priority.size, dtype=int)
    mask[order[:spec["solid_cells"]]] = 1
    return mask.reshape(priority.shape).tolist()


def propose_design(request):
    """Connected, energy-guided material exchange with no private physics calls."""
    from scipy.ndimage import convolve, generate_binary_structure, label

    domain = np.asarray(request["domain"], dtype=bool)
    pads = np.asarray(request["pads"], dtype=bool)
    target = int(request["target"])
    step = int(request["step"])
    rng = np.random.default_rng([request["seed"], step])
    structure = generate_binary_structure(domain.ndim, 1)
    kernel = structure.astype(float)
    kernel[(1,) * domain.ndim] = 0.0
    axes = np.indices(domain.shape, dtype=float)
    x = (axes[0] + 0.5) / domain.shape[0]
    y = np.abs(2 * (axes[1] + 0.5) / domain.shape[1] - 1)
    # Bending favors outer fibers; preserve a shear-transfer web as well.
    web = 1 - np.abs(2 * (axes[-1] + 0.5) / domain.shape[-1] - 1)
    if domain.ndim == 2:
        web = 1 - y
    prior = (0.25 + 0.75 * (1 - x)) * y**2 + 0.25 * web
    tie = rng.random(domain.shape) * 1e-8

    def connected(mask):
        return label(mask, structure=structure)[1] == 1

    best = request["best"]
    if best is None:
        # Start from the fixed flange/web reference when feasible. Exp 01
        # spent most of its five solves improving a weak initial geometry.
        from automodsim.strategies import generate
        mask = generate(request, np.array([0.75, 0.10, 0.65]))
        if (not connected(mask) or mask.sum() > target
                or not mask[pads].all() or (mask & ~domain).any()):
            # Preserve Exp 01's connected construction for irregular domains.
            mask = domain.copy()
            for idx in np.argsort((prior + tie).ravel()):
                if mask.sum() <= target:
                    break
                if pads.flat[idx] or not mask.flat[idx]:
                    continue
                mask.flat[idx] = False
                if not connected(mask):
                    mask.flat[idx] = True
            if mask.sum() > target:
                raise ValueError("connected construction cannot satisfy target")
    else:
        mask = np.array(best["mask"], dtype=bool)
        original = mask.copy()
        energy = np.asarray(best["energy"], dtype=float)
        energy = energy / max(float(energy.max()), 1e-30)
        neighbors = convolve(mask.astype(float), kernel, mode="constant")
        # Exp 04 improved 3D but hurt 2D. Test dimension-dependent
        # normalization, without case names, seed-specific rules or FEM.
        exponent = 1.0 if domain.ndim == 2 else 0.5
        adjacent = convolve(energy, kernel, mode="constant") / np.maximum(neighbors, 1)**exponent
        # Exp 02's larger late exchanges degraded compliance in 2D and
        # the final 3D proposal. Test a bounded local exchange schedule.
        batch = min(1 + (step - 1) % 2, max(1, target // 12))
        added = np.zeros_like(mask)
        for _ in range(batch):
            available = domain & ~mask & ~original & (
                convolve(mask.astype(float), kernel, mode="constant") > 0
            )
            if not available.any():
                break
            add_score = adjacent + 0.12 * prior + tie
            add = int(np.argmax(np.where(available, add_score, -np.inf)))
            mask.flat[add] = True
            added.flat[add] = True
            # Couple removal to the added cell through a weak spatial cost.
            # Energy remains the primary ranking, not a hard local radius.
            add_coord = np.asarray(np.unravel_index(add, domain.shape))
            distance = np.sum(np.abs(axes - add_coord.reshape((-1,) + (1,) * domain.ndim)), axis=0)
            distance /= max(1, sum(size - 1 for size in domain.shape))
            remove_score = energy + 0.08 * prior + 0.10 * distance + tie
            removed = False
            for idx in np.argsort(remove_score.ravel()):
                if not mask.flat[idx] or pads.flat[idx] or added.flat[idx]:
                    continue
                mask.flat[idx] = False
                if connected(mask):
                    removed = True
                    break
                mask.flat[idx] = True
            if not removed:
                mask.flat[add] = False
                added.flat[add] = False
                break
    return {"mask": mask.astype(int).tolist()}
