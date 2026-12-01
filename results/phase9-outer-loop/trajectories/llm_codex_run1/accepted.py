from collections import deque
import numpy as np
from scipy.ndimage import convolve, label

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
            break
        cell = min(frontier, key=lambda i: (-priority[i], i))
        frontier.remove(cell)
        solid.add(cell)
        frontier.update(i for i in graph[cell] if i not in solid)
    result = np.zeros(pads.size, dtype=bool)
    result[list(solid)] = True
    return result


def _connected_projection(domain, pads, target, priority, graph):
    """Carve low-priority cells while preserving pads and face connectivity."""
    if np.any(pads & ~domain) or not max(1, pads.sum()) <= target:
        raise ValueError("invalid pads or target cell count")
    priority = np.asarray(priority).ravel()
    if label(domain)[1] == 1:
        solid = domain.ravel().copy()
        candidates = np.flatnonzero(domain & ~pads)
        order = candidates[np.argsort(priority[candidates], kind="stable")]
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


def _geometry(domain, pads, problem):
    """Estimate bending leverage on sections transverse to the pad span."""
    ndim = domain.ndim
    spacing = np.broadcast_to(np.asarray(problem.get("spacing", 1.0), dtype=float), (ndim,))
    load_axes = []
    for axis in problem.get("load_axes", ()):
        if isinstance(axis, str):
            axis = {"x": 0, "y": 1, "z": 2}.get(axis.lower().lstrip("+-"), -1)
        if isinstance(axis, (int, np.integer)) and 0 <= axis < ndim:
            load_axes.append(axis)
    load_axes = sorted(set(load_axes))

    grid = np.indices(domain.shape, dtype=float)
    pad_coords = np.where(pads if pads.any() else domain)
    span_lengths = np.array([np.ptp(coords) for coords in pad_coords]) * spacing
    transverse_spans = span_lengths.copy()
    transverse_spans[load_axes] = 0
    span = int(np.argmax(transverse_spans if transverse_spans.any() else span_lengths))
    bending_axes = [axis for axis in load_axes if axis != span and domain.shape[axis] > 1]
    if not bending_axes:
        return np.zeros(domain.shape), spacing

    section_axes = tuple(axis for axis in range(ndim) if axis != span)
    section_size = np.maximum(1, domain.sum(axis=section_axes, keepdims=True))
    leverage = np.zeros(domain.shape)
    for axis in bending_axes:
        coord = grid[axis] * spacing[axis]
        neutral = (coord * domain).sum(axis=section_axes, keepdims=True) / section_size
        depth = max(spacing[axis], 0.5 * (domain.shape[axis] - 1) * spacing[axis])
        leverage += ((coord - neutral) / depth) ** 2

    stations = pad_coords[span]
    length = max(1, np.ptp(stations))
    position = np.clip((grid[span] - stations.min()) / length, 0.0, 1.0)
    bc_type = problem.get("bc_type")
    if bc_type == "simply_supported":
        moment = 0.25 + 0.75 * 4 * position * (1 - position)
    elif bc_type in ("cantilever", "mounting_bracket"):
        # A larger terminal pad group is a hint about the clamped end.
        end_width = 0.2 * length
        near = np.count_nonzero(stations <= stations.min() + end_width)
        far = np.count_nonzero(stations >= stations.max() - end_width)
        orientation = (near - far) / (near + far)
        moment = 0.65 + 0.35 * orientation * (1 - 2 * position)
    else:
        moment = 1.0
    return np.clip(leverage / len(bending_axes), 0.0, 1.0) * moment, spacing


def _sensitivity(domain, mask, energy, spacing):
    """Spread occupied-cell energy along domain faces with sample normalization."""
    values = np.maximum(np.where(mask & np.isfinite(energy), energy, 0.0), 0.0)
    positive = values[values > 0]
    if positive.size:
        scale = np.quantile(positive, 0.95)
        values = np.minimum(values, scale) / scale

    kernel = np.zeros((3,) * domain.ndim)
    center = (1,) * domain.ndim
    kernel[center] = 1.0
    for axis, weight in enumerate(np.min(spacing) / spacing):
        for offset in (0, 2):
            index = list(center)
            index[axis] = offset
            kernel[tuple(index)] = weight

    total = values
    weight = mask.astype(float)
    for _ in range(2):
        total = convolve(total, kernel, mode="constant") * domain
        weight = convolve(weight, kernel, mode="constant") * domain
    local = total / np.maximum(weight, 1e-12)
    return 0.6 * local + 0.4 * np.where(mask, values, local)


def _opposing_support(mask, priority, spacing):
    """Estimate reinforcement where a void can join two loaded solid faces."""
    support = np.zeros(mask.shape)
    loaded = np.where(mask, np.maximum(priority, 0.0), 0.0)
    for axis, weight in enumerate(np.min(spacing) / spacing):
        middle = [slice(None)] * mask.ndim
        lower = middle.copy()
        upper = middle.copy()
        middle[axis] = slice(1, -1)
        lower[axis] = slice(None, -2)
        upper[axis] = slice(2, None)
        middle = tuple(middle)
        # The weaker side limits the evidence for a load path through the void.
        pair = weight * np.minimum(loaded[tuple(lower)], loaded[tuple(upper)])
        support[middle] = np.maximum(support[middle], pair)
    return np.where(mask, 0.0, support)


def _exchange(mask, pads, graph, priority, sensitivity, spacing, target, swaps,
              excluded_additions=()):
    """Exchange material while the estimated marginal gain remains useful."""
    solid = mask.ravel().copy()
    incumbent = solid.copy()
    donors = incumbent & ~pads.ravel()
    priority = priority.ravel()
    occupied = int(solid.sum())
    moves = []
    first_gain = None

    def contacts(cell):
        return sum(int(solid[i]) for i in graph[cell])

    for _ in range(swaps):
        surviving = (solid & incumbent).reshape(mask.shape)
        support = _opposing_support(surviving, sensitivity, spacing).ravel()
        frontier = {
            i for cell in np.flatnonzero(solid)
            for i in graph[cell] if not solid[i] and not incumbent[i]
        }
        frontier.difference_update(excluded_additions)
        additions = sorted(
            ((priority[cell] + 0.045 * contacts(cell) + 0.20 * support[cell], cell)
             for cell in frontier),
            key=lambda item: (-item[0], item[1]),
        )
        for benefit, new in additions:
            solid[new] = True
            if occupied < target:
                occupied += 1
                moves.append((new, None))
                break

            removals = sorted(
                (priority[cell] + 0.025 * contacts(cell), cell)
                for cell in np.flatnonzero(solid & donors)
            )
            threshold = -np.inf if first_gain is None else 0.35 * first_gain
            donor = next(
                ((cost, old) for cost, old in removals
                 if benefit - cost > threshold and _can_remove(solid, graph, old)),
                None,
            )
            if donor is not None:
                cost, old = donor
                solid[old] = False
                moves.append((new, old))
                if first_gain is None:
                    first_gain = max(0.0, benefit - cost)
                break
            solid[new] = False
        else:
            break
    return solid.reshape(mask.shape), moves


def _retry_exchange(mask, pads, graph, priority, sensitivity, spacing, target, rejected):
    """Backtrack within the first exchange before trying other starting cells."""
    cap = max(1, round(0.09 * mask.sum()))
    exchange_args = (mask, pads, graph, priority, sensitivity, spacing, target)
    proposal, first_moves = _exchange(*exchange_args, cap)
    if not rejected or not first_moves:
        return proposal

    retry_cap = max(1, len(first_moves) // 2)
    if len(first_moves) > 1:
        if rejected == 1:
            prefix = mask.copy()
            for added, removed in first_moves[:retry_cap]:
                prefix.flat[added] = True
                if removed is not None:
                    prefix.flat[removed] = False
            return prefix
        # Backtracking consumes one retry and shares the original first addition.
        rejected -= 1

    excluded_additions = {first_moves[0][0]}
    for _ in range(rejected):
        alternative, moves = _exchange(*exchange_args, retry_cap, excluded_additions)
        if not moves:
            return mask
        excluded_additions.add(moves[0][0])
        proposal = alternative
    return proposal


def propose_design(request):
    domain = np.asarray(request["domain"], dtype=bool)
    pads = np.asarray(request["pads"], dtype=bool)
    target = min(int(request["target"]), int(domain.sum()))
    step = int(request["step"])
    best = request["best"]
    graph = _face_graph(domain)
    leverage, spacing = _geometry(domain, pads, request["problem"])
    if best is None:
        rng = np.random.default_rng([int(request["seed"]), step])
        noise = rng.random(domain.shape)
        # Keep compact sections while moving material toward their outer fibers.
        compactness = np.zeros(domain.shape)
        for cell, neighbors in graph.items():
            compactness.flat[cell] = len(neighbors) / (2 * domain.ndim)
        priority = compactness + 0.35 * leverage + 0.025 * noise
        mask = _connected_projection(domain, pads, target, priority, graph)
    else:
        mask = np.asarray(best["mask"], dtype=bool)
        energy = np.asarray(best["energy"], dtype=float)
        params = best.get("params")
        best_step = params.get("step", step - 1) if isinstance(params, dict) else step - 1
        rejected = max(0, step - int(best_step) - 1)
        sensitivity = _sensitivity(domain, mask, energy, spacing)
        priority = sensitivity + 0.10 * leverage
        mask = _retry_exchange(mask, pads, graph, priority, sensitivity, spacing, target, rejected)

    return {"mask": mask.astype(int).tolist(), "params": {"step": step}}
