import heapq
from collections import deque
import numpy as np
from scipy import ndimage


def _bfs_distance(domain, seeds):
    """Multi-source BFS shortest path distance inside `domain` from boolean `seeds`."""
    shape = domain.shape
    dist = np.full(shape, np.inf, dtype=float)
    q = deque()
    for c in np.argwhere(seeds & domain):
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

    clamp_seeds, load_seeds = _split_pad_ends(domain, pads)
    d_clamp = _bfs_distance(domain, clamp_seeds)
    d_load = _bfs_distance(domain, load_seeds)
    finite_both = domain & np.isfinite(d_clamp) & np.isfinite(d_load)
    if np.any(finite_both):
        d_sum = np.where(finite_both, d_clamp + d_load, np.inf)
        l_geo = float(np.min(d_sum[finite_both]))
        slack = np.where(finite_both, d_sum - l_geo, float(nx + sum(shape)))
        width_tol = 0.5 * float(sum(shape[1:]))
        excess_slack = np.maximum(slack - width_tol, 0.0)
        max_ex = float(np.max(excess_slack[finite_both]))
        slack_norm = np.where(finite_both, excess_slack / max(max_ex, 1.0), 1.0)
    else:
        slack_norm = np.zeros(shape, dtype=float)

    coord_grids = {}
    u_grids = {}
    signed_u_grids = {}
    for ax in range(1, ndim):
        coords = np.arange(shape[ax], dtype=float)
        bshape = [1] * ndim
        bshape[ax] = shape[ax]
        cgrid = np.broadcast_to(coords.reshape(bshape), shape)
        coord_grids[ax] = cgrid
        ugrid = np.zeros(shape, dtype=float)
        sgrid = np.zeros(shape, dtype=float)
        for x in range(nx):
            sl = domain[x]
            if not np.any(sl):
                continue
            sub_coords = np.broadcast_to(coords.reshape(bshape[1:]), shape[1:])[sl]
            c_min = float(np.min(sub_coords))
            c_max = float(np.max(sub_coords))
            c_mid = 0.5 * (c_min + c_max)
            half_span = max(0.5 * (c_max - c_min), 0.5)
            signed = np.clip((cgrid[x] - c_mid) / half_span, -1.0, 1.0)
            sgrid[x] = signed
            ugrid[x] = np.abs(signed)
        u_grids[ax] = ugrid
        signed_u_grids[ax] = sgrid

    lever_terms = [u_grids[ax] ** 2 for ax in load_axes if ax in u_grids]
    if not lever_terms:
        lever_score = np.zeros(shape, dtype=float)
    elif len(lever_terms) == 1:
        lever_score = lever_terms[0]
    else:
        stacked = np.stack(lever_terms, axis=0)
        lever_score = 0.5 * np.max(stacked, axis=0) + 0.5 * np.mean(stacked, axis=0)

    x_norm = np.arange(nx, dtype=float) / max(nx - 1, 1)
    x_grid = np.broadcast_to(x_norm.reshape((-1,) + (1,) * (ndim - 1)), shape)
    taper = 1.0 - x_grid

    # Multiplicative bending-moment taper naturally narrows flanges toward tip
    moment_weight = (0.42 + 0.58 * taper) if ndim == 2 else (0.50 + 0.50 * taper)

    web_bonus = np.zeros(shape, dtype=float)
    if ndim == 3 and len(load_axes) == 1:
        non_load = [ax for ax in range(1, ndim) if ax not in load_axes]
        for ax in non_load:
            # Shear force V(x) is constant along span, so side shear webs stay continuous
            web_bonus += 0.32 * (u_grids[ax] ** 2)

    # 2D periodic X-truss shear-web ribs couple top/bottom flanges into discrete lightening holes
    truss_web = np.zeros(shape, dtype=float)
    if ndim == 2 and 1 in signed_u_grids:
        y_signed = signed_u_grids[1]
        p1 = 2.0 * x_grid + 0.5 * y_signed
        p2 = 2.0 * x_grid - 0.5 * y_signed
        truss_web = 0.45 * (1.0 - 0.25 * x_grid) * np.maximum(
            np.cos(np.pi * p1) ** 4, np.cos(np.pi * p2) ** 4
        )

    # Unloaded free-end corner suppression outside load cone
    cone_penalty = np.zeros(shape, dtype=float)
    load_coords = np.argwhere(load_seeds)
    if load_coords.size > 0:
        x_load = float(np.max(load_coords[:, 0]))
        x_idx_grid = np.broadcast_to(
            np.arange(nx, dtype=float).reshape((-1,) + (1,) * (ndim - 1)), shape
        )
        dx = np.maximum(x_load - x_idx_grid, 0.0)
        for ax in range(1, ndim):
            c_lmin = float(np.min(load_coords[:, ax]))
            c_lmax = float(np.max(load_coords[:, ax]))
            cgrid = coord_grids[ax]
            d_out = np.maximum(0.0, np.maximum(c_lmin - cgrid, cgrid - c_lmax))
            cone_limit = 0.85 * dx + 0.5
            half_span_ax = max(0.5 * float(shape[ax] - 1), 0.5)
            excess = np.maximum(d_out - cone_limit, 0.0) / half_span_ax
            cone_penalty += excess

    tip_gusset = np.where(np.isfinite(d_load), np.exp(-d_load / 1.8), 0.0)

    score = (
        moment_weight * lever_score
        + web_bonus
        + truss_web
        + 0.24 * taper
        + 0.32 * tip_gusset
        - 1.40 * cone_penalty
        - 0.15 * slack_norm
    )
    score = np.where(domain, score, -1e9)
    return score


def _build_flat_neighbors(shape):
    """Build adjacency list of flat indices for face connectivity."""
    ndim = len(shape)
    size = int(np.prod(shape))
    strides = [1] * ndim
    for ax in range(ndim - 2, -1, -1):
        strides[ax] = strides[ax + 1] * shape[ax + 1]

    neighbors = [[] for _ in range(size)]
    for idx, c in enumerate(np.ndindex(shape)):
        nbrs = neighbors[idx]
        for ax in range(ndim):
            if c[ax] > 0:
                nbrs.append(idx - strides[ax])
            if c[ax] + 1 < shape[ax]:
                nbrs.append(idx + strides[ax])
    return neighbors


def _bridge_components(seed_mask, domain, score, target):
    """Connect all connected components of `seed_mask` inside `domain` using weighted Dijkstra."""
    shape = domain.shape
    ndim = domain.ndim
    struct = ndimage.generate_binary_structure(ndim, 1)
    labeled, n_comp = ndimage.label(seed_mask, structure=struct)
    if n_comp <= 1:
        return seed_mask.copy()

    dom_scores = score[domain]
    s_min = float(np.min(dom_scores)) if dom_scores.size else 0.0
    s_max = float(np.max(dom_scores)) if dom_scores.size else 1.0
    s_span = max(s_max - s_min, 1e-12)
    norm_score = np.clip((score - s_min) / s_span, 0.0, 1.0)

    mask = seed_mask.copy()
    flat_domain = domain.ravel()
    flat_norm = norm_score.ravel()
    size = domain.size
    neighbors = _build_flat_neighbors(shape)
    step_weight = 1.5 if int(mask.sum()) + 2 * (n_comp - 1) < target else 0.25

    while True:
        labeled, n_comp = ndimage.label(mask, structure=struct)
        if n_comp <= 1:
            break
        flat_label = labeled.ravel()
        dist = np.full(size, np.inf, dtype=float)
        parent = np.full(size, -1, dtype=np.int32)
        pq = []
        for idx in np.flatnonzero(flat_label == 1):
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
                if not flat_domain[v] or flat_label[v] == 1:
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

    def push_frontier(u, allow_excluded=False):
        for v in neighbors[u]:
            if flat_domain[v] and not in_heap[v]:
                if not allow_excluded and flat_excl is not None and flat_excl[v]:
                    continue
                in_heap[v] = True
                heapq.heappush(pq, (-float(flat_score[v]), v))

    for u in np.flatnonzero(flat_mask):
        push_frontier(int(u), allow_excluded=False)

    while cur_count < target and pq:
        _, u = heapq.heappop(pq)
        if flat_mask[u]:
            continue
        flat_mask[u] = True
        cur_count += 1
        push_frontier(u, allow_excluded=False)

    if cur_count < target and flat_excl is not None:
        in_heap = flat_mask.copy()
        pq = []
        for u in np.flatnonzero(flat_mask):
            push_frontier(int(u), allow_excluded=True)
        while cur_count < target and pq:
            _, u = heapq.heappop(pq)
            if flat_mask[u]:
                continue
            flat_mask[u] = True
            cur_count += 1
            push_frontier(u, allow_excluded=True)

    return flat_mask.reshape(shape)


def _filter_energy_face(energy, solid_mask, domain):
    """Crisp face-only strain-energy filter avoiding diagonal neutral-core bleed."""
    ndim = domain.ndim
    face_kernel = ndimage.generate_binary_structure(ndim, 1).astype(float)
    center = (1,) * ndim
    face_kernel[center] = 0.0

    clean_e = np.where(domain & solid_mask, np.maximum(np.nan_to_num(energy, nan=0.0), 0.0), 0.0)
    nbr_sum_e = ndimage.convolve(clean_e, face_kernel, mode="constant", cval=0.0)
    dom_deg = np.maximum(ndimage.convolve(domain.astype(float), face_kernel, mode="constant", cval=0.0), 1.0)
    solid_deg = np.maximum(ndimage.convolve((domain & solid_mask).astype(float), face_kernel, mode="constant", cval=0.0), 1.0)

    solid_score = 0.75 * clean_e + 0.25 * (nbr_sum_e / solid_deg)
    void_score = 0.85 * (nbr_sum_e / dom_deg)

    raw = np.where(solid_mask, solid_score, void_score)
    raw = np.where(domain, raw, 0.0)
    e_max = float(np.max(raw[domain])) if np.any(domain) else 0.0
    if e_max > 1e-15:
        raw = raw / e_max
    return raw


def _safe_sequential_remove(mask, pads, sensitivity, n_remove):
    """Remove up to `n_remove` lowest-sensitivity cells while strictly preserving 1-connectivity."""
    shape = mask.shape
    ndim = mask.ndim
    struct = ndimage.generate_binary_structure(ndim, 1)
    work = mask.copy()
    excluded = np.zeros(shape, dtype=bool)

    movable_coords = np.argwhere(work & ~pads)
    if movable_coords.size == 0:
        return work, excluded

    scores = np.array([sensitivity[tuple(c)] for c in movable_coords])
    order = np.argsort(scores, kind="mergesort")

    removed = 0
    for idx in order:
        if removed >= n_remove:
            break
        c = tuple(int(v) for v in movable_coords[idx])
        slices = tuple(slice(max(0, c[a] - 1), min(shape[a], c[a] + 2)) for a in range(ndim))
        local = work[slices].copy()
        local_c = tuple(c[a] - slices[a].start for a in range(ndim))
        local[local_c] = False
        _, n_local = ndimage.label(local, structure=struct)
        if n_local == 1:
            work[c] = False
            excluded[c] = True
            removed += 1
        elif n_local > 1:
            work[c] = False
            _, n_global = ndimage.label(work, structure=struct)
            if n_global == 1:
                excluded[c] = True
                removed += 1
            else:
                work[c] = True

    return work, excluded


def propose_design(request):
    """Propose a feasible, connected 0/1 design mask for 2D/3D compliance minimization."""
    domain = np.asarray(request["domain"], dtype=bool)
    pads = np.asarray(request["pads"], dtype=bool) & domain
    target = int(request["target"])
    step = int(request.get("step", 0))
    problem = request.get("problem", {})
    best = request.get("best")

    analytical_score = _compute_analytical_score(domain, pads, problem)

    if best is None or step == 0 or "energy" not in best or best["energy"] is None:
        seed_mask = _bridge_components(pads, domain, analytical_score, target)
        mask = _grow_connected(seed_mask, domain, analytical_score, target)
        return {
            "mask": mask.astype(int).tolist(),
            "params": {"mode": "analytical", "step": step},
        }

    best_mask = np.asarray(best["mask"], dtype=bool) & domain
    best_energy = np.asarray(best["energy"], dtype=float)
    best_params = best.get("params") or {}
    last_best_step = int(best_params.get("step", 0))

    base_fracs = {1: 0.045, 2: 0.030, 3: 0.020, 4: 0.012}
    swap_frac = base_fracs.get(step, max(0.012, 0.045 * (0.7 ** max(step - 1, 0))))
    rejections = max(0, (step - 1) - last_best_step)
    if rejections > 0:
        swap_frac *= 0.55 ** rejections

    filtered_e = _filter_energy_face(best_energy, best_mask, domain)
    dom_a = analytical_score[domain]
    a_min = float(np.min(dom_a)) if dom_a.size else 0.0
    a_max = float(np.max(dom_a)) if dom_a.size else 1.0
    a_norm = np.clip((analytical_score - a_min) / max(a_max - a_min, 1e-12), 0.0, 1.0)
    prior_w = 0.06 + 0.04 * min(rejections, 2)
    sensitivity = np.where(domain, filtered_e + prior_w * a_norm, -1e9)

    n_remove = max(1, int(round(swap_frac * target)))
    seed_mask, excluded = _safe_sequential_remove(best_mask, pads, sensitivity, n_remove)

    struct = ndimage.generate_binary_structure(domain.ndim, 1)
    _, n_comp = ndimage.label(seed_mask | pads, structure=struct)
    if n_comp > 1:
        seed_mask = _bridge_components(seed_mask | pads, domain, sensitivity, target)

    mask = _grow_connected(seed_mask, domain, sensitivity, target, excluded=excluded)

    return {
        "mask": mask.astype(int).tolist(),
        "params": {
            "mode": "beso_face",
            "step": step,
            "swap_frac": float(swap_frac),
            "n_removed": int(excluded.sum()),
        },
    }
