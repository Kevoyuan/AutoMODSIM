import heapq
from collections import deque
import numpy as np
from scipy import ndimage


def _face_offsets(shape):
    """Return flat index offsets and coordinate deltas for face-connected neighbors."""
    ndim = len(shape)
    strides = []
    stride = 1
    for s in reversed(shape):
        strides.append(stride)
        stride *= s
    strides = list(reversed(strides))
    deltas = []
    for axis in range(ndim):
        for sign in (-1, 1):
            vec = [0] * ndim
            vec[axis] = sign
            deltas.append((tuple(vec), sign * strides[axis]))
    return deltas


def _bfs_distance(domain, seeds):
    """Multi-source BFS shortest path distance inside `domain` from boolean `seeds`."""
    shape = domain.shape
    dist = np.full(shape, np.inf, dtype=float)
    q = deque()
    seed_coords = np.argwhere(seeds & domain)
    for c in seed_coords:
        t = tuple(int(v) for v in c)
        dist[t] = 0.0
        q.append(t)
    if not q:
        return dist
    ndim = len(shape)
    dirs = []
    for ax in range(ndim):
        for s in (-1, 1):
            v = [0] * ndim
            v[ax] = s
            dirs.append(tuple(v))
    while q:
        cur = q.popleft()
        d_next = dist[cur] + 1.0
        for dv in dirs:
            nxt = tuple(cur[i] + dv[i] for i in range(ndim))
            if all(0 <= nxt[i] < shape[i] for i in range(ndim)):
                if domain[nxt] and dist[nxt] > d_next:
                    dist[nxt] = d_next
                    q.append(nxt)
    return dist


def _split_pad_ends(domain, pads):
    """Identify clamped-end and loaded-end pad seeds inside `domain`."""
    nx = domain.shape[0]
    active_pads = pads & domain
    xs = np.where(active_pads)[0]
    if xs.size == 0:
        clamp_seeds = np.zeros_like(domain, dtype=bool)
        load_seeds = np.zeros_like(domain, dtype=bool)
        clamp_seeds[0] = domain[0]
        load_seeds[-1] = domain[-1]
        return clamp_seeds, load_seeds

    x_min, x_max = int(xs.min()), int(xs.max())
    if x_min == x_max:
        clamp_seeds = active_pads.copy()
        load_seeds = np.zeros_like(domain, dtype=bool)
        load_seeds[-1] = domain[-1]
        return clamp_seeds, load_seeds

    mid = 0.5 * (x_min + x_max)
    x_grid = np.arange(nx).reshape((-1,) + (1,) * (domain.ndim - 1))
    clamp_seeds = active_pads & (x_grid <= mid)
    load_seeds = active_pads & (x_grid > mid)
    if not np.any(clamp_seeds):
        clamp_seeds = active_pads & (x_grid == x_min)
    if not np.any(load_seeds):
        load_seeds = active_pads & (x_grid == x_max)
    return clamp_seeds, load_seeds


def _compute_analytical_score(domain, pads, problem):
    """Compute physics-informed structural priority field inside `domain`."""
    shape = domain.shape
    ndim = domain.ndim
    nx = shape[0]
    load_axes = problem.get("load_axes") or [1]
    load_axes = [int(ax) for ax in load_axes if 0 <= int(ax) < ndim]
    if not load_axes:
        load_axes = [1] if ndim > 1 else [0]

    # 1. Geodesic path slack between clamped and loaded ends inside domain
    clamp_seeds, load_seeds = _split_pad_ends(domain, pads)
    d_clamp = _bfs_distance(domain, clamp_seeds)
    d_load = _bfs_distance(domain, load_seeds)
    finite_both = domain & np.isfinite(d_clamp) & np.isfinite(d_load)
    if np.any(finite_both):
        d_sum = np.where(finite_both, d_clamp + d_load, np.inf)
        l_geo = float(np.min(d_sum[finite_both]))
        slack = np.where(finite_both, d_sum - l_geo, float(nx + sum(shape)))
        max_slack = float(np.max(slack[finite_both]))
        slack_norm = np.where(finite_both, slack / max(max_slack, 1.0), 1.0)
    else:
        slack_norm = np.zeros(shape, dtype=float)

    # 2. Cross-sectional bending lever arm per x-slice along active load_axes
    lever_terms = []
    for ax in load_axes:
        coords = np.arange(shape[ax], dtype=float)
        bshape = [1] * ndim
        bshape[ax] = shape[ax]
        coord_grid = np.broadcast_to(coords.reshape(bshape), shape)

        lever_ax = np.zeros(shape, dtype=float)
        # Compute local cross-section bounds per x-slice to handle L-brackets/tapers
        for x in range(nx):
            sl = domain[x]
            if not np.any(sl):
                continue
            sub_coords = np.broadcast_to(
                coords.reshape(bshape[1:]), shape[1:]
            )[sl]
            c_min = float(np.min(sub_coords))
            c_max = float(np.max(sub_coords))
            c_mid = 0.5 * (c_min + c_max)
            half_span = max(0.5 * (c_max - c_min), 0.5)
            u = np.abs(coord_grid[x] - c_mid) / half_span
            lever_ax[x] = np.clip(u, 0.0, 1.0) ** 2
        lever_terms.append(lever_ax)

    if len(lever_terms) == 1:
        lever_score = lever_terms[0]
    else:
        stacked = np.stack(lever_terms, axis=0)
        # Hollow closed-section box/tube for multi-axis bending + torsion
        lever_score = 0.5 * np.max(stacked, axis=0) + 0.5 * np.mean(stacked, axis=0)

    # 3. Longitudinal bending moment taper (largest near clamped root x=0)
    x_norm = np.arange(nx, dtype=float) / max(nx - 1, 1)
    taper = np.broadcast_to(
        (1.0 - x_norm).reshape((-1,) + (1,) * (ndim - 1)), shape
    )

    # Combine terms: prioritize outer bending flanges, root taper, and direct load path
    score = lever_score + 0.32 * taper - 0.45 * slack_norm
    score = np.where(domain, score, -1e9)
    return score


def _bridge_components(seed_mask, domain, score, target):
    """Connect all connected components of `seed_mask` inside `domain` using weighted Dijkstra."""
    shape = domain.shape
    ndim = domain.ndim
    struct = ndimage.generate_binary_structure(ndim, 1)
    labeled, n_comp = ndimage.label(seed_mask, structure=struct)
    if n_comp <= 1:
        return seed_mask.copy()

    # Normalize score to [0, 1] inside domain for strictly positive edge costs
    dom_scores = score[domain]
    s_min = float(np.min(dom_scores)) if dom_scores.size else 0.0
    s_max = float(np.max(dom_scores)) if dom_scores.size else 1.0
    s_span = max(s_max - s_min, 1e-12)
    norm_score = np.clip((score - s_min) / s_span, 0.0, 1.0)

    mask = seed_mask.copy()
    flat_domain = domain.ravel()
    flat_norm = norm_score.ravel()
    size = domain.size

    # Precompute neighbor lists for fast flat-index graph traversal
    neighbors = _build_flat_neighbors(shape)

    # Use light penalty when close to target to avoid unnecessary detours
    step_weight = 2.0 if int(mask.sum()) + 2 * (n_comp - 1) < target else 0.25

    while True:
        labeled, n_comp = ndimage.label(mask, structure=struct)
        if n_comp <= 1:
            break
        # Grow Dijkstra from component 1 until hitting any cell with label > 1
        flat_label = labeled.ravel()
        dist = np.full(size, np.inf, dtype=float)
        parent = np.full(size, -1, dtype=np.int32)
        pq = []
        comp1 = np.flatnonzero(flat_label == 1)
        for idx in comp1:
            idx_i = int(idx)
            dist[idx_i] = 0.0
            heapq.heappush(pq, (0.0, idx_i))

        hit_idx = -1
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            if flat_label[u] > 1:
                hit_idx = u
                break
            for v in neighbors[u]:
                if not flat_domain[v]:
                    continue
                if flat_label[v] == 1:
                    continue
                w = 1.0 + step_weight * (1.0 - float(flat_norm[v]))
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    parent[v] = u
                    heapq.heappush(pq, (nd, v))

        if hit_idx == -1:
            break
        cur = hit_idx
        flat_mask = mask.ravel()
        while cur != -1:
            flat_mask[cur] = True
            cur = int(parent[cur])
        mask = flat_mask.reshape(shape)

    return mask


def _build_flat_neighbors(shape):
    """Build adjacency list of flat indices for face connectivity."""
    ndim = len(shape)
    size = int(np.prod(shape))
    strides = [1] * ndim
    for ax in range(ndim - 2, -1, -1):
        strides[ax] = strides[ax + 1] * shape[ax + 1]

    neighbors = [[] for _ in range(size)]
    coords = np.ndindex(shape)
    for idx, c in enumerate(coords):
        nbrs = neighbors[idx]
        for ax in range(ndim):
            if c[ax] > 0:
                nbrs.append(idx - strides[ax])
            if c[ax] + 1 < shape[ax]:
                nbrs.append(idx + strides[ax])
    return neighbors


def _grow_connected(seed_mask, domain, score, target, excluded=None):
    """Best-first face-connected frontier growth from `seed_mask` up to `target`."""
    shape = domain.shape
    mask = (seed_mask & domain).copy()
    cur_count = int(mask.sum())
    if cur_count >= target:
        return mask

    neighbors = _build_flat_neighbors(shape)
    flat_mask = mask.ravel()
    flat_domain = domain.ravel()
    flat_score = score.ravel()
    flat_excl = excluded.ravel() if excluded is not None else None

    in_heap = flat_mask.copy()
    pq = []

    def push_frontier(u):
        for v in neighbors[u]:
            if flat_domain[v] and not in_heap[v]:
                if flat_excl is not None and flat_excl[v]:
                    continue
                in_heap[v] = True
                heapq.heappush(pq, (-float(flat_score[v]), v))

    for u in np.flatnonzero(flat_mask):
        push_frontier(int(u))

    while cur_count < target and pq:
        _, u = heapq.heappop(pq)
        if flat_mask[u]:
            continue
        flat_mask[u] = True
        cur_count += 1
        push_frontier(u)

    # Fallback: if exclusions prevented reaching `target`, allow excluded domain cells
    if cur_count < target and flat_excl is not None:
        in_heap = flat_mask.copy()
        pq = []
        for u in np.flatnonzero(flat_mask):
            for v in neighbors[int(u)]:
                if flat_domain[v] and not in_heap[v]:
                    in_heap[v] = True
                    heapq.heappush(pq, (-float(flat_score[v]), v))
        while cur_count < target and pq:
            _, u = heapq.heappop(pq)
            if flat_mask[u]:
                continue
            flat_mask[u] = True
            cur_count += 1
            for v in neighbors[u]:
                if flat_domain[v] and not in_heap[v]:
                    in_heap[v] = True
                    heapq.heappush(pq, (-float(flat_score[v]), v))

    return flat_mask.reshape(shape)


def _filter_energy(energy, domain):
    """Domain-normalized spatial filter of element strain energy."""
    ndim = domain.ndim
    kernel_shape = (3,) * ndim
    kernel = np.zeros(kernel_shape, dtype=float)
    center = (1,) * ndim
    for idx in np.ndindex(kernel_shape):
        manhattan = sum(abs(idx[a] - center[a]) for a in range(ndim))
        if manhattan == 0:
            kernel[idx] = 2.0
        elif manhattan == 1:
            kernel[idx] = 1.0
        elif manhattan == 2:
            kernel[idx] = 0.35
        else:
            kernel[idx] = 0.15

    clean_e = np.where(domain, np.maximum(np.nan_to_num(energy, nan=0.0), 0.0), 0.0)
    num = ndimage.convolve(clean_e, kernel, mode="constant", cval=0.0)
    den = ndimage.convolve(domain.astype(float), kernel, mode="constant", cval=0.0)
    filtered = np.where(domain & (den > 1e-12), num / np.maximum(den, 1e-12), 0.0)
    e_max = float(np.max(filtered[domain])) if np.any(domain) else 0.0
    if e_max > 1e-15:
        filtered = filtered / e_max
    return filtered


def _prune_to_pad_components(mask, pads, domain, score, target):
    """Keep components containing pads (and bridge them if split)."""
    struct = ndimage.generate_binary_structure(domain.ndim, 1)
    labeled, n_comp = ndimage.label(mask, structure=struct)
    if n_comp <= 1:
        return mask
    pad_labels = set(int(v) for v in labeled[pads & mask] if v > 0)
    if not pad_labels:
        return _bridge_components(pads & domain, domain, score, target)
    kept = np.isin(labeled, list(pad_labels))
    kept |= (pads & domain)
    if len(pad_labels) > 1 or not np.all(kept[pads & domain]):
        kept = _bridge_components(kept, domain, score, target)
    return kept


def propose_design(request):
    """Propose a feasible, connected 0/1 design mask for 2D/3D compliance minimization."""
    domain = np.asarray(request["domain"], dtype=bool)
    pads = np.asarray(request["pads"], dtype=bool) & domain
    target = int(request["target"])
    step = int(request.get("step", 0))
    problem = request.get("problem", {})
    best = request.get("best")

    analytical_score = _compute_analytical_score(domain, pads, problem)

    # Step 0 or no feasible design yet: construct analytical physics-informed design
    if best is None or step == 0 or "energy" not in best or best["energy"] is None:
        seed_mask = _bridge_components(pads, domain, analytical_score, target)
        mask = _grow_connected(seed_mask, domain, analytical_score, target)
        return {
            "mask": mask.astype(int).tolist(),
            "params": {"mode": "analytical", "step": step},
        }

    # BESO-style strain-energy sensitivity refinement from current best
    best_mask = np.asarray(best["mask"], dtype=bool) & domain
    best_energy = np.asarray(best["energy"], dtype=float)
    best_params = best.get("params") or {}
    last_best_step = int(best_params.get("step", 0))

    # Schedule swap fraction; decay further if previous step did not improve best
    base_fracs = {1: 0.12, 2: 0.08, 3: 0.05, 4: 0.03}
    swap_frac = base_fracs.get(step, max(0.02, 0.12 * (0.65 ** max(step - 1, 0))))
    rejections = max(0, (step - 1) - last_best_step)
    if rejections > 0:
        swap_frac *= 0.55 ** rejections

    filtered_e = _filter_energy(best_energy, domain)
    # Normalize analytical score to [0, 1] as gentle geometric tie-breaker
    dom_a = analytical_score[domain]
    a_min = float(np.min(dom_a)) if dom_a.size else 0.0
    a_max = float(np.max(dom_a)) if dom_a.size else 1.0
    a_norm = np.clip((analytical_score - a_min) / max(a_max - a_min, 1e-12), 0.0, 1.0)
    sensitivity = np.where(domain, filtered_e + 0.05 * a_norm, -1e9)

    movable_coords = np.argwhere(best_mask & ~pads)
    if movable_coords.size == 0:
        return {
            "mask": best_mask.astype(int).tolist(),
            "params": {"mode": "beso_noop", "step": step},
        }

    n_remove = max(1, int(round(swap_frac * target)))
    n_remove = min(n_remove, len(movable_coords))

    movable_scores = np.array([sensitivity[tuple(c)] for c in movable_coords])
    remove_order = np.argsort(movable_scores, kind="mergesort")[:n_remove]

    reduced_mask = best_mask.copy()
    excluded = np.zeros_like(domain, dtype=bool)
    for idx in remove_order:
        c = tuple(int(v) for v in movable_coords[idx])
        reduced_mask[c] = False
        excluded[c] = True

    reduced_mask |= pads
    seed_mask = _prune_to_pad_components(reduced_mask, pads, domain, sensitivity, target)
    mask = _grow_connected(seed_mask, domain, sensitivity, target, excluded=excluded)

    return {
        "mask": mask.astype(int).tolist(),
        "params": {
            "mode": "beso",
            "step": step,
            "swap_frac": float(swap_frac),
            "n_remove": int(n_remove),
        },
    }
