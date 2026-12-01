import heapq
from collections import deque
import numpy as np
from scipy import ndimage


def _face_structure(ndim):
    struct = np.zeros((3,) * ndim, dtype=bool)
    center = (1,) * ndim
    for ax in range(ndim):
        for delta in (-1, 1):
            idx = list(center)
            idx[ax] += delta
            struct[tuple(idx)] = True
    return struct


def _neighbors(idx, shape):
    ndim = len(shape)
    for ax in range(ndim):
        v = idx[ax]
        if v > 0:
            nxt = list(idx)
            nxt[ax] = v - 1
            yield tuple(nxt)
        if v + 1 < shape[ax]:
            nxt = list(idx)
            nxt[ax] = v + 1
            yield tuple(nxt)


def _is_connected(mask):
    total = int(mask.sum())
    if total <= 1:
        return True
    struct = _face_structure(mask.ndim)
    _, ncomp = ndimage.label(mask, structure=struct)
    return ncomp == 1


def _connect_pads(domain, pads, priority):
    """Connect all pad components inside domain using lowest-cost (highest-priority) paths."""
    shape = domain.shape
    struct = _face_structure(domain.ndim)
    mask = (pads & domain).copy()
    if mask.sum() == 0:
        # Fallback: pick highest priority cell in domain
        masked_p = np.where(domain, priority, -np.inf)
        best_idx = np.unravel_index(int(np.argmax(masked_p)), shape)
        mask[best_idx] = True
        return mask

    # Normalize priority to [0, 1] inside domain for Dijkstra edge weights
    dom_vals = priority[domain]
    p_min = float(dom_vals.min()) if dom_vals.size else 0.0
    p_max = float(dom_vals.max()) if dom_vals.size else 1.0
    p_span = max(p_max - p_min, 1e-12)
    cost_grid = np.where(domain, 1.05 - (priority - p_min) / p_span, np.inf)

    labeled, ncomp = ndimage.label(mask, structure=struct)
    if ncomp <= 1:
        return mask

    # Iteratively connect component 1 to the nearest other component via Dijkstra
    reached = labeled == 1
    while True:
        remaining = mask & ~reached
        if not np.any(remaining):
            break
        dist = np.full(shape, np.inf, dtype=np.float64)
        parent = {}
        pq = []
        for idx in zip(*np.where(reached)):
            dist[idx] = 0.0
            heapq.heappush(pq, (0.0, idx))

        target_hit = None
        while pq:
            d, cur = heapq.heappop(pq)
            if d > dist[cur]:
                continue
            if remaining[cur]:
                target_hit = cur
                break
            for nb in _neighbors(cur, shape):
                if not domain[nb]:
                    continue
                step_cost = 0.0 if mask[nb] else float(cost_grid[nb])
                nd = d + step_cost
                if nd < dist[nb]:
                    dist[nb] = nd
                    parent[nb] = cur
                    heapq.heappush(pq, (nd, nb))

        if target_hit is None:
            break
        # Trace back path and add to mask
        cur = target_hit
        while cur in parent:
            mask[cur] = True
            cur = parent[cur]
        # Recompute connected component containing component 1
        labeled, ncomp = ndimage.label(mask, structure=struct)
        if ncomp <= 1:
            break
        seed_idx = tuple(int(c[0]) for c in np.where(reached))
        reached = labeled == labeled[seed_idx]

    return mask


def _grow_connected_to_target(seed_mask, domain, priority, target):
    """Greedily grow a single connected mask to exact volume target by highest priority."""
    shape = domain.shape
    mask = seed_mask.copy()
    count = int(mask.sum())
    if count >= target:
        return mask

    in_heap = mask.copy()
    pq = []
    # Seed heap with all domain neighbors of current mask
    for idx in zip(*np.where(mask)):
        for nb in _neighbors(idx, shape):
            if domain[nb] and not in_heap[nb]:
                in_heap[nb] = True
                heapq.heappush(pq, (-float(priority[nb]), nb))

    while count < target and pq:
        _, cur = heapq.heappop(pq)
        if mask[cur]:
            continue
        mask[cur] = True
        count += 1
        for nb in _neighbors(cur, shape):
            if domain[nb] and not in_heap[nb]:
                in_heap[nb] = True
                heapq.heappush(pq, (-float(priority[nb]), nb))

    return mask


def _prior_field(domain, pads, problem):
    """Compute load-axis-aware structural priority field (flanges + web + root taper)."""
    shape = domain.shape
    ndim = domain.ndim
    nx = shape[0]
    load_axes = list(problem.get("load_axes", [1]))

    # Normalized span coordinate x_hat in [0, 1] from clamped x=0 to loaded x=nx-1
    x_coords = np.arange(nx, dtype=np.float64) / max(1, nx - 1)
    # Bending moment decreases linearly from 1 at x=0 to 0 at x=nx-1; keep floor for shear
    taper = 1.0 - 0.55 * x_coords
    taper_grid = taper.reshape((nx,) + (1,) * (ndim - 1))

    # Per-slice local centroid and half-extent along transverse axes (handles L-brackets)
    bend_score = np.zeros(shape, dtype=np.float64)
    web_score = np.zeros(shape, dtype=np.float64)

    for ix in range(nx):
        sl_dom = domain[ix]
        if not np.any(sl_dom):
            continue
        coords = np.indices(sl_dom.shape, dtype=np.float64)
        norm_dists = {}
        for ax in range(1, ndim):
            c_ax = coords[ax - 1]
            dom_vals = c_ax[sl_dom]
            c_min, c_max = float(dom_vals.min()), float(dom_vals.max())
            c_mid = 0.5 * (c_min + c_max)
            half_span = max(0.5 * (c_max - c_min), 0.5)
            norm_dists[ax] = np.abs(c_ax - c_mid) / half_span

        if ndim == 2:
            dy = norm_dists[1]
            # Strong top/bottom flanges + slight shear-web preference near center/ends
            bend_score[ix] = dy ** 2
            web_score[ix] = 0.12 * np.exp(-3.0 * (dy ** 2))
        else:
            dy = norm_dists[1]
            dz = norm_dists[2]
            if 1 in load_axes and 2 in load_axes:
                # Biaxial bending: hollow box / perimeter tube maximizes both Iy and Iz
                bend_score[ix] = 0.65 * np.maximum(dy, dz) ** 2 + 0.35 * (dy ** 2 + dz ** 2) * 0.5
                web_score[ix] = 0.05 * np.maximum(dy, dz)
            elif 2 in load_axes and 1 not in load_axes:
                # Uniaxial bending along z: flanges at z extremes + central web in y
                bend_score[ix] = dz ** 2
                web_score[ix] = 0.28 * np.exp(-4.0 * (dy ** 2))
            else:
                # Uniaxial bending along y: flanges at y extremes + central web in z
                bend_score[ix] = dy ** 2
                web_score[ix] = 0.28 * np.exp(-4.0 * (dz ** 2))

    # Add a mild bonus near pads to ensure smooth load transfer into mounts/loads
    pad_dist = ndimage.distance_transform_edt(~pads)
    pad_bonus = 0.15 * np.exp(-0.5 * pad_dist)

    priority = (0.30 + 1.0 * bend_score + web_score) * taper_grid + pad_bonus
    return np.where(domain, priority, -1e9)


def _beso_sensitivity(best_mask, energy, domain, sigma=1.1):
    """Compute filtered BESO sensitivity for solid and void cells via normalized convolution."""
    m = best_mask.astype(np.float64)
    e = np.where(best_mask, np.maximum(energy, 0.0), 0.0)
    e_scale = float(np.percentile(e[best_mask], 95)) if np.any(best_mask) else 1.0
    if e_scale <= 1e-18:
        e_scale = float(e.max()) if float(e.max()) > 0 else 1.0
    e_norm = e / e_scale

    num = ndimage.gaussian_filter(e_norm * m, sigma=sigma, mode="nearest")
    den = ndimage.gaussian_filter(m, sigma=sigma, mode="nearest")

    # Solid sensitivity: blend local raw energy with smoothed energy
    smooth_solid = num / np.maximum(den, 1e-8)
    sens_solid = 0.55 * e_norm + 0.45 * smooth_solid

    # Void sensitivity: damped normalized convolution rewards void cells bordered by
    # multiple high-energy solid cells
    sens_void = num / (den + 0.25)

    return np.where(domain, sens_solid, -1e9), np.where(domain, sens_void, -1e9)


def _can_remove_without_disconnecting(mask, idx):
    """Check if removing solid cell idx preserves single face-connected component."""
    shape = mask.shape
    solid_nbs = [nb for nb in _neighbors(idx, shape) if mask[nb]]
    if len(solid_nbs) <= 1:
        return True

    # Fast local check: are all solid_nbs mutually connected within 3x3(x3) neighborhood excluding idx?
    # If not, fall back to BFS from solid_nbs[0] to verify all other solid_nbs are reachable.
    mask[idx] = False
    target_set = set(solid_nbs[1:])
    visited = {solid_nbs[0]}
    q = deque([solid_nbs[0]])
    found = 0
    while q:
        cur = q.popleft()
        for nb in _neighbors(cur, shape):
            if mask[nb] and nb not in visited:
                visited.add(nb)
                if nb in target_set:
                    found += 1
                    if found == len(target_set):
                        mask[idx] = True
                        return True
                q.append(nb)
    mask[idx] = True
    return False


def _beso_swap(best_mask, energy, domain, pads, target, swap_frac, sigma):
    """Connectivity-preserving BESO swap of lowest-energy solid cells with highest-sensitivity void cells."""
    sens_solid, sens_void = _beso_sensitivity(best_mask, energy, domain, sigma=sigma)
    mask = (best_mask & domain) | (pads & domain)
    struct = _face_structure(domain.ndim)

    # Ensure current mask is connected
    if not _is_connected(mask):
        mask = _connect_pads(domain, pads, sens_solid)
        mask = _grow_connected_to_target(mask, domain, sens_solid, target)
        return mask

    # Boundary void cells adjacent to current solid
    dilated = ndimage.binary_dilation(mask, structure=struct)
    cand_void = dilated & domain & (~mask)

    k_swap = max(1, int(round(target * swap_frac)))
    void_coords = list(zip(*np.where(cand_void)))
    void_coords.sort(key=lambda idx: float(sens_void[idx]), reverse=True)

    # Determine how many void cells we can add (also fill any unused volume up to target)
    current_vol = int(mask.sum())
    deficit = max(0, target - current_vol)
    n_add = min(len(void_coords), k_swap + deficit)

    added_set = set()
    for idx in void_coords[:n_add]:
        mask[idx] = True
        added_set.add(idx)

    # Now remove lowest-sensitivity non-pad solid cells (excluding newly added cells)
    # until mask.sum() <= target, preserving face connectivity at every removal
    to_remove = int(mask.sum()) - target
    if to_remove > 0:
        removable = mask & (~pads)
        solid_coords = [idx for idx in zip(*np.where(removable)) if idx not in added_set]
        solid_coords.sort(key=lambda idx: float(sens_solid[idx]))

        removed = 0
        for idx in solid_coords:
            if removed >= to_remove:
                break
            if _can_remove_without_disconnecting(mask, idx):
                mask[idx] = False
                removed += 1

        # If we still exceed target (e.g., many bridges), also allow undoing lowest-sens added cells
        if int(mask.sum()) > target and added_set:
            added_sorted = sorted(added_set, key=lambda idx: float(sens_void[idx]))
            for idx in added_sorted:
                if int(mask.sum()) <= target:
                    break
                if _can_remove_without_disconnecting(mask, idx):
                    mask[idx] = False

    # Safety fallback if still over target
    if int(mask.sum()) > target:
        base = _connect_pads(domain, pads, sens_solid)
        mask = _grow_connected_to_target(base, domain, sens_solid, target)

    return mask


def propose_design(request):
    domain = np.asarray(request["domain"], dtype=bool)
    pads = np.asarray(request["pads"], dtype=bool) & domain
    target = int(request["target"])
    step = int(request["step"])
    problem = request.get("problem", {})
    best = request.get("best", None)

    if best is None or best.get("energy") is None or step == 0:
        priority = _prior_field(domain, pads, problem)
        base = _connect_pads(domain, pads, priority)
        mask = _grow_connected_to_target(base, domain, priority, target)
        params = {"mode": "prior", "step": step, "load_axes": list(problem.get("load_axes", [1]))}
    else:
        best_mask = np.asarray(best["mask"], dtype=bool)
        energy = np.asarray(best["energy"], dtype=np.float64)
        # Trust-region swap fraction decays with step
        swap_schedule = [0.14, 0.09, 0.055, 0.03, 0.02]
        sigma_schedule = [1.15, 1.05, 0.95, 0.85, 0.8]
        idx = min(max(step - 1, 0), len(swap_schedule) - 1)
        swap_frac = swap_schedule[idx]
        sigma = sigma_schedule[idx]
        mask = _beso_swap(best_mask, energy, domain, pads, target, swap_frac, sigma)
        params = {"mode": "beso_swap", "step": step, "swap_frac": swap_frac, "sigma": sigma}

    return {
        "mask": mask.astype(int).tolist(),
        "params": params,
    }
