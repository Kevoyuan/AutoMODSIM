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
    minimum-cost paths (lower cost = higher score)."""
    labeled, n_comp = ndimage.label(mask, structure=struct)
    if n_comp <= 1:
        return mask

    mask = mask.copy()
    dom_scores = score[domain]
    max_s = float(np.max(dom_scores)) if dom_scores.size > 0 else 1.0
    min_s = float(np.min(dom_scores)) if dom_scores.size > 0 else 0.0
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

        dist = np.full(mask.shape, np.inf, dtype=float)
        parent = {}
        heap = []

        for pt in np.argwhere(labeled == 1):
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


def _safe_prune(mask, protected, score, target, struct, skip_rank=0):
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
    if skip_rank > 0 and len(order) > excess + skip_rank:
        order = np.concatenate([order[skip_rank:], order[:skip_rank]])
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

    if not load_axes:
        load_axes = [1]
    active_axes = [a for a in load_axes if 1 <= a < ndim]
    if not active_axes:
        active_axes = [1]

    # Per-x-slice normalized transverse coordinates in [-1, 1]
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

    if len(active_axes) == 1:
        ax = active_axes[0]
        dy = np.abs(norm_offset[ax])

        if ndim == 2:
            # 2D cantilever: full-height outer flanges + X-braced shear web + mild tip chamfer
            moment = 1.0 - 0.35 * x_norm
            flange = 1.6 * (dy ** 2)
            phase = (2.0 * x_norm) % 1.0
            tri = 1.0 - 2.0 * np.abs(phase - 0.5)
            diag1 = np.exp(-((dy - tri) / 0.32) ** 2)
            diag2 = np.exp(-((dy - (1.0 - tri)) / 0.32) ** 2)
            truss_web = 0.70 * np.maximum(diag1, diag2)
            tip_chamfer = 1.2 * np.maximum(0.0, x_norm - 0.78) * np.maximum(0.0, dy - 0.45)
            score = moment * (1.0 + flange) + truss_web - tip_chamfer
        else:
            # 3D uniaxial: Timoshenko cantilever beam strain-energy density + I-beam web recess
            other_axes = [a for a in range(1, ndim) if a != ax]
            dz = np.abs(norm_offset[other_axes[0]])
            # Bending energy ~ (1 - c*x)^2 * dy^2; shear energy ~ (1 - dy^2)
            bend_energy = ((1.0 - 0.80 * x_norm) ** 2) * (0.20 + 2.20 * (dy ** 2))
            shear_energy = 0.42 * (1.0 - 0.70 * (dy ** 2))
            # Mild I-beam recess on unloaded z-sides in mid-height zone
            mid_height = np.maximum(0.0, 1.0 - dy ** 2)
            web_recess = 0.36 * mid_height * (dz ** 2) * (0.45 + 0.55 * x_norm)
            score = bend_energy + shear_energy - web_recess
    else:
        # 3D biaxial: tapered hollow box/tube maximizing I_y + I_z
        moment = 1.0 - 0.45 * x_norm
        bend = np.zeros(shape, dtype=float)
        for ax in active_axes:
            bend += norm_offset[ax] ** 2
        bend /= float(len(active_axes))
        end_tie = 0.25 * (np.exp(-((x_norm) / 0.16) ** 2) + np.exp(-((1.0 - x_norm) / 0.16) ** 2))
        score = moment * (1.0 + 2.2 * bend) + end_tie

    score = np.where(domain, score, -1e9)
    score[pads] = 1e6
    return score


def _solid_normalized_filter(energy, solid_mask, sigma):
    """Filter strain energy normalized ONLY by solid volume weight so thin walls
    adjacent to voids are never diluted by zero-energy void cells."""
    e = np.maximum(np.asarray(energy, dtype=float), 0.0)
    e = np.where(solid_mask, e, 0.0)
    num = ndimage.gaussian_filter(e, sigma=sigma, mode="constant", cval=0.0)
    den = ndimage.gaussian_filter(solid_mask.astype(float), sigma=sigma, mode="constant", cval=0.0)
    return np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)


def _domain_normalized_filter(energy, solid_mask, domain, sigma):
    """Filter strain energy normalized by design domain weight so void cells
    with multiple high-energy solid neighbors outrank 1-face isolated protrusions."""
    e = np.maximum(np.asarray(energy, dtype=float), 0.0)
    e = np.where(solid_mask, e, 0.0)
    num = ndimage.gaussian_filter(e, sigma=sigma, mode="constant", cval=0.0)
    den = ndimage.gaussian_filter(domain.astype(float), sigma=sigma, mode="constant", cval=0.0)
    return np.where(domain & (den > 1e-9), num / np.maximum(den, 1e-9), 0.0)


def _face_neighbor_count(mask, struct):
    kernel = struct.astype(int)
    center = tuple(s // 2 for s in kernel.shape)
    kernel[center] = 0
    return ndimage.convolve(mask.astype(int), kernel, mode="constant", cval=0)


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
            "params": {"mode": "prior_v4", "step": step, "load_axes": load_axes},
        }

    best_mask = (np.asarray(best["mask"], dtype=bool) & domain) | pads
    energy = np.asarray(best["energy"], dtype=float)
    e_pos = np.maximum(np.where(best_mask, energy, 0.0), 0.0)

    # Adaptive backtracking line-search based on consecutive non-improving steps
    best_params = best.get("params") or {}
    best_step = int(best_params.get("step", 0))
    fails = max(0, step - best_step - 1)

    base_fracs = {1: 0.050, 2: 0.036, 3: 0.024, 4: 0.015}
    base_frac = base_fracs.get(step, 0.015)
    swap_frac = base_frac * (0.5 ** fails)
    k_swap = max(1, int(round(target * swap_frac)))

    sigma_s = max(0.50, 0.70 - 0.05 * step)
    sigma_v = max(0.65, 0.90 - 0.05 * step)

    # 1. Solid retention score: true strain energy + solid-normalized filter (no void dilution)
    sens_solid = _solid_normalized_filter(e_pos, best_mask, sigma=sigma_s)
    e_scale = float(np.max(e_pos)) if np.any(e_pos > 0) else 1.0
    ss_scale = float(np.max(sens_solid[best_mask])) if np.any(best_mask) and np.max(sens_solid[best_mask]) > 0 else 1.0
    solid_score = 0.80 * (e_pos / max(e_scale, 1e-12)) + 0.20 * (sens_solid / max(ss_scale, 1e-12))

    # 2. Void growth score: domain-normalized filter * face-contact factor (anti-protrusion)
    sens_void = _domain_normalized_filter(e_pos, best_mask, domain, sigma=sigma_v)
    sv_scale = float(np.max(sens_void)) if np.any(sens_void > 0) else 1.0
    n_nbrs = _face_neighbor_count(best_mask, struct).astype(float)
    max_faces = float(2 * domain.ndim)
    contact_factor = np.sqrt(np.maximum(n_nbrs, 0.0) / max_faces)
    void_score = (sens_void / max(sv_scale, 1e-12)) * (0.4 + 0.6 * contact_factor)

    frontier = ndimage.binary_dilation(best_mask, structure=struct) & domain & ~best_mask

    # Anti-stagnation rank shift when backtracking repeats at small k_swap
    skip_rank = max(0, fails - 1) if k_swap <= 2 else 0

    mask = best_mask.copy()
    newly_added = np.zeros_like(mask, dtype=bool)
    f_coords = np.argwhere(frontier)
    if len(f_coords) > 0:
        f_vals = np.array([void_score[tuple(pt)] for pt in f_coords], dtype=float)
        order_f = np.argsort(f_vals)[::-1]
        if skip_rank > 0 and len(order_f) > k_swap + skip_rank:
            order_f = np.concatenate([order_f[skip_rank:], order_f[:skip_rank]])
        take = min(k_swap, len(order_f))
        for i in order_f[:take]:
            pt = tuple(f_coords[i])
            mask[pt] = True
            newly_added[pt] = True

    combined_score = np.where(best_mask, solid_score, void_score)
    mask = _connect_components(mask, domain, combined_score, struct)

    protected = pads | newly_added
    if int(mask.sum()) > target:
        mask = _safe_prune(mask, protected, solid_score, target, struct, skip_rank=skip_rank)
    if int(mask.sum()) > target:
        mask = _safe_prune(mask, pads, solid_score, target, struct, skip_rank=0)
    if int(mask.sum()) < target:
        mask = _grow_to_target(mask, domain, void_score, target, struct)

    return {
        "mask": mask.astype(int).tolist(),
        "params": {
            "mode": "beso_antiprotrusion",
            "step": step,
            "fails": int(fails),
            "k_swap": int(k_swap),
            "skip_rank": int(skip_rank),
        },
    }
