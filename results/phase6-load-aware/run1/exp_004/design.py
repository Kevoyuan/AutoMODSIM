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


def _anisotropic_face_kernel(ndim, axial_w=1.0, trans_w=0.30):
    kernel = np.zeros((3,) * ndim, dtype=np.float64)
    center = (1,) * ndim
    for ax in range(ndim):
        w = axial_w if ax == 0 else trans_w
        for delta in (-1, 1):
            idx = list(center)
            idx[ax] += delta
            kernel[tuple(idx)] = w
    return kernel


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
        masked_p = np.where(domain, priority, -np.inf)
        best_idx = np.unravel_index(int(np.argmax(masked_p)), shape)
        mask[best_idx] = True
        return mask

    dom_vals = priority[domain]
    p_min = float(dom_vals.min()) if dom_vals.size else 0.0
    p_max = float(dom_vals.max()) if dom_vals.size else 1.0
    p_span = max(p_max - p_min, 1e-12)
    cost_grid = np.where(domain, 1.05 - (priority - p_min) / p_span, np.inf)

    labeled, ncomp = ndimage.label(mask, structure=struct)
    if ncomp <= 1:
        return mask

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
        cur = target_hit
        while cur in parent:
            mask[cur] = True
            cur = parent[cur]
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
    """Beam-mechanics (bending moment^2 + span-persistent shear web) structural priority field."""
    shape = domain.shape
    ndim = domain.ndim
    nx = shape[0]
    load_axes = list(problem.get("load_axes", [1]))

    x_coords = np.arange(nx, dtype=np.float64) / max(1, nx - 1)
    # Bending energy scales as M(x)^2 ~ (1 - c*x)^2
    bend_axial = (1.0 - 0.72 * x_coords) ** 2
    # Shear force is constant along x; keep mild axial preference for root
    shear_axial = 1.0 - 0.12 * x_coords

    priority = np.full(shape, -1e9, dtype=np.float64)

    for ix in range(nx):
        sl_dom = domain[ix]
        if not np.any(sl_dom):
            continue
        coords = np.indices(sl_dom.shape, dtype=np.float64)
        signed_dists = {}
        norm_dists = {}
        for ax in range(1, ndim):
            c_ax = coords[ax - 1]
            dom_vals = c_ax[sl_dom]
            c_min, c_max = float(dom_vals.min()), float(dom_vals.max())
            c_mid = 0.5 * (c_min + c_max)
            half_span = max(0.5 * (c_max - c_min), 0.5)
            signed_dists[ax] = (c_ax - c_mid) / half_span
            norm_dists[ax] = np.abs(signed_dists[ax])

        ba = bend_axial[ix]
        sa = shear_axial[ix]

        if ndim == 2:
            dy = norm_dists[1]
            ys = signed_dists[1]
            xh = x_coords[ix]
            # Bending flanges decay with M(x)^2 toward the free tip (Mitchell taper)
            u_bend = 2.4 * ba * (dy ** 2) + 0.30 * ba
            # Span-persistent X-truss diagonal shear web
            phase1 = np.abs(((xh * 2.0) % 2.0) - 1.0) * 2.0 - 1.0
            phase2 = -phase1
            d1 = np.abs(ys - phase1)
            d2 = np.abs(ys - phase2)
            truss = np.maximum(np.exp(-4.5 * (d1 ** 2)), np.exp(-4.5 * (d2 ** 2)))
            u_shear = 0.65 * sa * truss + 0.35 * sa * np.exp(-2.5 * (dy ** 2)) * (xh ** 1.5)
            priority[ix] = np.maximum(u_bend, u_shear) + 0.25 * u_bend
        else:
            dy = norm_dists[1]
            dz = norm_dists[2]
            if 1 in load_axes and 2 in load_axes:
                # Biaxial bending: outer perimeter shell with quadratic root taper
                r_box = np.maximum(dy, dz)
                r_rad = 0.5 * (dy ** 2 + dz ** 2)
                u_bend = 2.2 * ba * (0.70 * (r_box ** 2) + 0.30 * r_rad) + 0.18 * ba
                # Span-persistent perimeter shear shell so box stays closed toward tip
                u_shear = 0.55 * sa * (r_box ** 2)
                priority[ix] = np.maximum(u_bend, u_shear) + 0.25 * u_bend
            elif 2 in load_axes and 1 not in load_axes:
                # Uniaxial along z: thick root z-flanges tapering toward tip + outer y shear webs
                u_bend = 2.5 * ba * (dz ** 2) + 0.20 * ba
                u_shear = 0.60 * sa * (dy ** 2) + 0.15 * sa * (dz ** 2)
                priority[ix] = np.maximum(u_bend, u_shear) + 0.25 * u_bend
            else:
                # Uniaxial along y: thick root y-flanges tapering toward tip + outer z shear webs
                u_bend = 2.5 * ba * (dy ** 2) + 0.20 * ba
                u_shear = 0.60 * sa * (dz ** 2) + 0.15 * sa * (dy ** 2)
                priority[ix] = np.maximum(u_bend, u_shear) + 0.25 * u_bend

    # Mild bonus near pads to ensure smooth load transfer into mounts and loaded faces
    pad_dist = ndimage.distance_transform_edt(~pads)
    priority = priority + 0.20 * np.exp(-0.75 * pad_dist)
    return np.where(domain, priority, -1e9)


def _beso_sensitivity(best_mask, energy, domain, sigma=0.60, axial_w=1.0, trans_w=0.30):
    """Anisotropic-stencil BESO sensitivity to suppress transverse neutral-axis leakage."""
    m = best_mask.astype(np.float64)
    e = np.where(best_mask, np.maximum(energy, 0.0), 0.0)
    e_scale = float(np.percentile(e[best_mask], 95)) if np.any(best_mask) else 1.0
    if e_scale <= 1e-18:
        e_scale = float(e.max()) if float(e.max()) > 0 else 1.0
    e_norm = e / e_scale

    sigma_vec = [sigma] + [sigma * 0.70] * (domain.ndim - 1)
    num = ndimage.gaussian_filter(e_norm * m, sigma=sigma_vec, mode="nearest")
    den = ndimage.gaussian_filter(m, sigma=sigma_vec, mode="nearest")

    smooth_solid = num / np.maximum(den, 1e-8)
    sens_solid = 0.80 * e_norm + 0.20 * smooth_solid

    kernel = _anisotropic_face_kernel(domain.ndim, axial_w=axial_w, trans_w=trans_w)
    nb_e = ndimage.convolve(e_norm * m, kernel, mode="constant", cval=0.0)
    nb_c = ndimage.convolve(m, kernel, mode="constant", cval=0.0)
    face_void = nb_e / (nb_c + 0.45)
    gauss_void = num / (den + 0.25)
    sens_void = 0.78 * face_void + 0.22 * gauss_void

    return np.where(domain, sens_solid, -1e9), np.where(domain, sens_void, -1e9)


def _can_remove_without_disconnecting(mask, idx):
    """Check if removing solid cell idx preserves single face-connected component."""
    shape = mask.shape
    solid_nbs = [nb for nb in _neighbors(idx, shape) if mask[nb]]
    if len(solid_nbs) <= 1:
        return True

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


def _beso_swap(best_mask, energy, domain, pads, target, swap_frac, sigma, staleness=0):
    """Connectivity-preserving BESO swap with anisotropic sensitivity and non-repeating stale offsets."""
    trans_w = max(0.12, 0.30 - 0.07 * staleness)
    sens_solid, sens_void = _beso_sensitivity(
        best_mask, energy, domain, sigma=sigma, axial_w=1.0, trans_w=trans_w
    )
    mask = (best_mask & domain) | (pads & domain)
    struct = _face_structure(domain.ndim)

    if not _is_connected(mask):
        mask = _connect_pads(domain, pads, sens_solid)
        mask = _grow_connected_to_target(mask, domain, sens_solid, target)
        return mask

    dilated = ndimage.binary_dilation(mask, structure=struct)
    cand_void = dilated & domain & (~mask)

    k_swap = max(1, int(round(target * swap_frac)))
    void_coords = list(zip(*np.where(cand_void)))
    void_coords.sort(key=lambda idx: float(sens_void[idx]), reverse=True)

    offset = 0
    if staleness >= 2 and len(void_coords) > k_swap + 1:
        offset = min(staleness - 1, len(void_coords) - k_swap)

    current_vol = int(mask.sum())
    deficit = max(0, target - current_vol)
    n_add = min(len(void_coords) - offset, k_swap + deficit)

    added_set = set()
    for idx in void_coords[offset : offset + n_add]:
        mask[idx] = True
        added_set.add(idx)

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

        if int(mask.sum()) > target and added_set:
            added_sorted = sorted(added_set, key=lambda idx: float(sens_void[idx]))
            for idx in added_sorted:
                if int(mask.sum()) <= target:
                    break
                if _can_remove_without_disconnecting(mask, idx):
                    mask[idx] = False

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
        best_params = best.get("params") or {}
        last_best_step = int(best_params.get("step", 0))
        staleness = max(0, (step - 1) - last_best_step)

        # Conservative initial trust region to avoid Step 1 overshoot from strong Step 0 prior
        base_schedule = [0.032, 0.022, 0.015, 0.010, 0.008]
        base_frac = base_schedule[min(max(step - 1, 0), len(base_schedule) - 1)]
        swap_frac = max(0.008, base_frac * (0.55 ** staleness))
        sigma = max(0.45, 0.60 - 0.05 * staleness)

        mask = _beso_swap(
            best_mask, energy, domain, pads, target, swap_frac, sigma, staleness=staleness
        )
        params = {
            "mode": "beso_swap",
            "step": step,
            "staleness": staleness,
            "swap_frac": round(swap_frac, 4),
            "sigma": round(sigma, 3),
        }

    return {
        "mask": mask.astype(int).tolist(),
        "params": params,
    }
