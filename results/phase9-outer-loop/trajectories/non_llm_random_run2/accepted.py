# GENOME: {"decay_rate": 0.835, "filter_mode": "gaussian_hybrid", "filter_radius": 1.277, "init_swap_frac": 0.0344, "prior_family": "bbox_shell", "prior_strength": 2.252, "stagnation_mode": "offset_scan", "symmetrize": true}
from collections import deque
import numpy as np
from scipy.ndimage import convolve, distance_transform_edt, gaussian_filter, label

GENOME = {'prior_family': 'bbox_shell', 'prior_strength': 2.252, 'filter_mode': 'gaussian_hybrid', 'filter_radius': 1.277, 'symmetrize': True, 'init_swap_frac': 0.0344, 'decay_rate': 0.835, 'stagnation_mode': 'offset_scan'}

def _face_graph(domain):
    """Map each domain cell's flat index to its face neighbors."""
    graph = {int(i): [] for i in np.flatnonzero(domain)}
    indices = np.arange(domain.size).reshape(domain.shape)
    for axis in range(domain.ndim):
        left = [slice(None)] * domain.ndim
        right = left.copy()
        left[axis] = slice(None, -1)
        right[axis] = slice(1, None)
        left, right = tuple(left), tuple(right)
        faces = domain[left] & domain[right]
        for a, b in zip(indices[left][faces].tolist(), indices[right][faces].tolist()):
            graph[a].append(b)
            graph[b].append(a)
    return graph


def _can_remove(solid, graph, cell):
    """Check that the remaining neighbors can still reach one another."""
    adjacent = [i for i in graph[cell] if solid[i]]
    if len(adjacent) <= 1:
        return True
    start, *rest = adjacent
    pending = set(rest)
    visited = {cell, start}
    stack = [start]
    while stack and pending:
        for i in graph[stack.pop()]:
            if solid[i] and i not in visited:
                visited.add(i)
                pending.discard(i)
                stack.append(i)
    return not pending


def _grow_connected(graph, pads, target, priority):
    """Join pad components by shortest face paths, then fill the frontier."""
    remaining = set(np.flatnonzero(pads).tolist())
    solid = {min(remaining) if remaining else min(graph, key=lambda i: (-priority[i], i))}
    remaining -= solid
    while remaining:
        parents = dict.fromkeys(solid)
        queue = deque(sorted(solid))
        while queue:
            cell = queue.popleft()
            if cell in remaining:
                break
            for neighbor in sorted(graph[cell], key=lambda i: (-priority[i], i)):
                if neighbor not in parents:
                    parents[neighbor] = cell
                    queue.append(neighbor)
        else:
            raise ValueError("domain does not connect all pads")
        while cell not in solid:
            solid.add(cell)
            remaining.discard(cell)
            cell = parents[cell]
        if len(solid) > target:
            raise ValueError("shortest pad paths exceed the target cell count")

    frontier = {i for cell in solid for i in graph[cell] if i not in solid}
    while len(solid) < target:
        if not frontier:
            raise ValueError("connected domain component is smaller than the target")
        cell = min(frontier, key=lambda i: (-priority[i], i))
        frontier.remove(cell)
        solid.add(cell)
        frontier.update(i for i in graph[cell] if i not in solid)
    result = np.zeros(pads.size, dtype=bool)
    result[list(solid)] = True
    return result


def _connected_projection(domain, pads, target, priority, graph, tie_break=None):
    """Carve low-priority cells while preserving pads and face connectivity."""
    if np.any(pads & ~domain) or not max(1, pads.sum()) <= target <= domain.sum():
        raise ValueError("invalid pads or target cell count")
    priority = np.asarray(priority).ravel()
    if label(domain)[1] == 1:
        solid = domain.ravel().copy()
        candidates = np.flatnonzero(domain & ~pads)
        if tie_break is None:
            order = candidates[np.argsort(priority[candidates], kind="stable")]
        else:
            order = candidates[np.lexsort((tie_break[candidates], priority[candidates]))]
        count = len(graph)
        while count > target:
            previous_count = count
            for cell in order:
                if solid[cell] and _can_remove(solid, graph, cell):
                    solid[cell] = False
                    count -= 1
                    if count == target:
                        break
            if count == previous_count:
                break
        if count == target:
            return solid.reshape(domain.shape)
    return _grow_connected(graph, pads.ravel(), target, priority).reshape(domain.shape)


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


def propose_design(request):
    return _genome_propose_template(request, GENOME)
