import heapq
import numpy as np
from scipy import ndimage


def _face_structure(ndim):
    return ndimage.generate_binary_structure(ndim, 1)


def _is_connected(mask, struct):
    if not np.any(mask):
        return True
    _, n_comp = ndimage.label(mask, structure=struct)
    return n_comp <= 1


def _locally_simple(mask, idx, struct):
    """Sufficient local condition: if all face-neighbors of idx in mask are
    mutually connected within the 3x3(x3) neighborhood excluding idx, then
    removing idx cannot disconnect mask globally."""
    ndim = mask.ndim
    slices = []
    local_center = []
    for ax in range(ndim):
        c = idx[ax]
        lo = max(0, c - 1)
        hi = min(mask.shape[ax], c + 2)
        slices.append(slice(lo, hi))
        local_center.append(c - lo)
    sub = mask[tuple(slices)].copy()
    sub[tuple(local_center)] = False

    # Collect face-neighbors of center inside sub
    nbrs = []
    for ax in range(ndim):
        for delta in (-1, 1):
            p = list(local_center)
            p[ax] += delta
            if 0 <= p[ax] < sub.shape[ax] and sub[tuple(p)]:
                nbrs.append(tuple(p))
    if len(nbrs) <= 1:
        return True

    labeled, _ = ndimage.label(sub, structure=struct)
    first_lbl = labeled[nbrs[0]]
    if first_lbl == 0:
        return False
    for p in nbrs[1:]:
        if labeled[p] != first_lbl:
            return False
    return True


def _connect_components(mask, domain, score, struct):
    """Connect all disconnected components of mask inside domain using
    minimum-cost paths (where lower cost = higher score)."""
    labeled, n_comp = ndimage.label(mask, structure=struct)
    if n_comp <= 1:
        return mask

    mask = mask.copy()
    max_s = float(np.max(score[domain])) if np.any(domain) else 1.0
    min_s = float(np.min(score[domain])) if np.any(domain) else 0.0
    span = max(max_s - min_s, 1e-9)
    cost_map = (max_s - score) / span + 0.05

    ndim = mask.ndim
    offsets = []
    for ax in range(ndim):
        for d in (-1, 1):
            off = [0] * ndim
            off[ax] = d
            offsets.append(tuple(off))

    while True:
        labeled, n_comp = ndimage.label(mask, structure=struct)
        if n_comp <= 1:
            break

        # Multi-source Dijkstra from component 1 to any other component (>1)
        dist = np.full(mask.shape, np.inf, dtype=float)
        parent = {}
        heap = []

        comp1_coords = np.argwhere(labeled == 1)
        for pt in comp1_coords:
            t = tuple(int(v) for v in pt)
            dist[t] = 0.0
            heapq.heappush(heap, (0.0, t))

        target_pt = None
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist[u]:
                continue
            if labeled[u] > 1:
                target_pt = u
                break
            for off in offsets:
                v = tuple(u[i] + off[i] for i in range(ndim))
                if any(v[i] < 0 or v[i] >= mask.shape[i] for i in range(ndim)):
                    continue
                if not domain[v]:
                    continue
                step_cost = 0.0 if mask[v] else float(cost_map[v])
                nd = d + step_cost
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(heap, (nd, v))

        if target_pt is None:
            break

        cur = target_pt
        while cur in parent:
            mask[cur] = True
            cur = parent[cur]

    return mask


def _safe_prune(mask, protected, score, target, struct):
    """Remove lowest-score non-protected cells while preserving single face-connectivity."""
    mask = mask.copy()
    excess = int(mask.sum()) - target
    if excess <= 0:
        return mask

    removable_coords = np.argwhere(mask & ~protected)
    if len(removable_coords) == 0:
        return mask

    vals = np.array([score[tuple(pt)] for pt in removable_coords], dtype=float)
    order = np.argsort(vals, kind="mergesort")
    sorted_pts = [tuple(int(v) for v in removable_coords[i]) for i in order]

    removed = 0
    for pt in sorted_pts:
        if removed >= excess:
            break
        if not mask[pt]:
            continue
        if _locally_simple(mask, pt, struct):
            mask[pt] = False
            removed += 1
        else:
            mask[pt] = False
            if _is_connected(mask, struct):
                removed += 1
            else:
                mask[pt] = True

    return mask


def _grow_to_target(mask, domain, score, target, struct):
    """Greedily add highest-score face-adjacent void cells until mask.sum() == target."""
    mask = mask.copy()
    deficit = target - int(mask.sum())
    if deficit <= 0:
        return mask

    while deficit > 0:
        frontier = ndimage.binary_dilation(mask, structure=struct) & domain & ~mask
        coords = np.argwhere(frontier)
        if len(coords) == 0:
            break
        vals = np.array([score[tuple(pt)] for pt in coords], dtype=float)
        take = min(deficit, max(1, len(coords) // 3))
        top_idx = np.argsort(vals)[-take:]
        for i in top_idx:
            mask[tuple(coords[i])] = True
        deficit = target - int(mask.sum())

    return mask


def _build_connected_mask(score, domain, pads, target):
    struct = _face_structure(domain.ndim)
    target = min(int(target), int(domain.sum()))
    mask = pads.copy()

    # Select top-scoring cells up to target
    avail = domain & ~pads
    rem = max(0, target - int(mask.sum()))
    if rem > 0 and np.any(avail):
        coords = np.argwhere(avail)
        vals = np.array([score[tuple(pt)] for pt in coords], dtype=float)
        take = min(rem, len(coords))
        top_idx = np.argsort(vals)[-take:]
        for i in top_idx:
            mask[tuple(coords[i])] = True

    mask = _connect_components(mask, domain, score, struct)
    if int(mask.sum()) > target:
        mask = _safe_prune(mask, pads, score, target, struct)
    if int(mask.sum()) < target:
        mask = _grow_to_target(mask, domain, score, target, struct)
    return mask


def _prior_score(domain, pads, load_axes):
    ndim = domain.ndim
    shape = domain.shape
    grids = np.indices(shape, dtype=float)
    nx = shape[0]
    x_norm = grids[0] / max(nx - 1, 1)

    # Cantilever bending moment tapers from clamped x=0 to loaded x=nx-1
    moment = 1.0 - 0.55 * x_norm

    if not load_axes:
        load_axes = [1]
    active_axes = [a for a in load_axes if 1 <= a < ndim]
    if not active_axes:
        active_axes = [1]

    # Compute per-x-slice centroid and half-span for each transverse axis
    norm_offset = {}
    for ax in range(1, ndim):
        d_arr = np.zeros(shape, dtype=float)
        global_coords = np.where(domain)[ax]
        g_center = float(np.mean(global_coords)) if len(global_coords) > 0 else 0.5 * (shape[ax] - 1)
        g_half = max(0.5 * (float(np.max(global_coords)) - float(np.min(global_coords))), 0.5) if len(global_coords) > 0 else 0.5
        for ix in range(nx):
            sl = domain[ix]
            if np.any(sl):
                idx_ax = np.where(sl)[ax - 1]
                c_min = float(np.min(idx_ax))
                c_max = float(np.max(idx_ax))
                c_mid = 0.5 * (c_min + c_max)
                half = max(0.5 * (c_max - c_min), 0.5)
            else:
                c_mid = g_center
                half = g_half
            d_arr[ix] = (grids[ax][ix] - c_mid) / half
        norm_offset[ax] = d_arr

    # Bending stiffness priority: maximize second moment of area along active load axes
    bend = np.zeros(shape, dtype=float)
    for ax in active_axes:
        bend += norm_offset[ax] ** 2
    bend /= float(len(active_axes))

    # For 3D uniaxial loads, favor a centered shear web along the unloaded transverse axis
    web_bonus = np.zeros(shape, dtype=float)
    inactive_axes = [ax for ax in range(1, ndim) if ax not in active_axes]
    if inactive_axes:
        for ax in inactive_axes:
            web_bonus += 0.25 * (1.0 - norm_offset[ax] ** 2)

    # Mild shear-web tie near pads and mid-span
    end_tie = 0.20 * (np.exp(-((x_norm) / 0.18) ** 2) + np.exp(-((1.0 - x_norm) / 0.18) ** 2))

    score = moment * (1.0 + 2.0 * bend + web_bonus) + end_tie
    score = np.where(domain, score, -1e9)
    score[pads] = 1e6
    return score


def _filter_sensitivity(energy, domain, sigma=0.85):
    e = np.maximum(np.asarray(energy, dtype=float), 0.0)
    e = np.where(domain, e, 0.0)
    num = ndimage.gaussian_filter(e, sigma=sigma, mode="constant", cval=0.0)
    den = ndimage.gaussian_filter(domain.astype(float), sigma=sigma, mode="constant", cval=0.0)
    sens = np.where(domain & (den > 1e-12), num / np.maximum(den, 1e-12), 0.0)
    return sens


def propose_design(request):
    domain = np.asarray(request["domain"], dtype=bool)
    pads = np.asarray(request["pads"], dtype=bool) & domain
    target = int(request["target"])
    step = int(request.get("step", 0))
    problem = request.get("problem", {})
    load_axes = list(problem.get("load_axes", [1]))
    best = request.get("best")

    struct = _face_structure(domain.ndim)

    if best is None or best.get("energy") is None or best.get("mask") is None:
        score = _prior_score(domain, pads, load_axes)
        mask = _build_connected_mask(score, domain, pads, target)
        return {
            "mask": mask.astype(int).tolist(),
            "params": {"mode": "prior", "step": step, "load_axes": load_axes},
        }

    best_mask = np.asarray(best["mask"], dtype=bool) & domain
    best_mask |= pads
    energy = np.asarray(best["energy"], dtype=float)

    # Decaying BESO evolution schedule over steps 1..4
    if step <= 1:
        swap_frac, sigma = 0.10, 0.90
    elif step == 2:
        swap_frac, sigma = 0.06, 0.85
    elif step == 3:
        swap_frac, sigma = 0.035, 0.80
    else:
        swap_frac, sigma = 0.02, 0.75

    sens = _filter_sensitivity(energy, domain, sigma=sigma)

    # Blend filtered sensitivity with slight local energy to distinguish interior cells
    e_pos = np.maximum(np.where(domain, energy, 0.0), 0.0)
    e_scale = float(np.max(e_pos)) if np.any(e_pos > 0) else 1.0
    s_scale = float(np.max(sens)) if np.any(sens > 0) else 1.0
    score = 0.75 * (sens / max(s_scale, 1e-12)) + 0.25 * (e_pos / max(e_scale, 1e-12))

    # Add top-sensitivity void neighbors adjacent to best_mask
    frontier = ndimage.binary_dilation(best_mask, structure=struct) & domain & ~best_mask
    k_swap = max(1, int(round(target * swap_frac)))

    mask = best_mask.copy()
    newly_added = np.zeros_like(mask, dtype=bool)
    f_coords = np.argwhere(frontier)
    if len(f_coords) > 0:
        f_vals = np.array([score[tuple(pt)] for pt in f_coords], dtype=float)
        take = min(k_swap, len(f_coords))
        top_idx = np.argsort(f_vals)[-take:]
        for i in top_idx:
            pt = tuple(f_coords[i])
            mask[pt] = True
            newly_added[pt] = True

    mask = _connect_components(mask, domain, score, struct)

    # Prune lowest-sensitivity solid cells while protecting pads and newly added cells
    protected = pads | newly_added
    if int(mask.sum()) > target:
        mask = _safe_prune(mask, protected, score, target, struct)
    # If still over target (e.g., too many protected), allow pruning newly_added too
    if int(mask.sum()) > target:
        mask = _safe_prune(mask, pads, score, target, struct)
    if int(mask.sum()) < target:
        mask = _grow_to_target(mask, domain, score, target, struct)

    return {
        "mask": mask.astype(int).tolist(),
        "params": {
            "mode": "beso",
            "step": step,
            "swap_frac": swap_frac,
            "sigma": sigma,
            "k_swap": int(k_swap),
        },
    }
