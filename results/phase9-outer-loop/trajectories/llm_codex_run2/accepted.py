from collections import deque

import numpy as np
from scipy.ndimage import convolve, distance_transform_edt, label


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


def _connected_projection(domain, pads, target, priority, graph):
    """Carve low-priority cells while preserving pads and face connectivity."""
    priority = priority.ravel()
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


def _working_domain(domain, pads, target):
    """Use a single component and treat target as an upper bound."""
    if np.any(pads & ~domain) or target < max(1, pads.sum()):
        raise ValueError("invalid pads or target cell count")
    components, count = label(domain)
    if count == 0:
        raise ValueError("empty design domain")
    if count > 1:
        pad_components = np.unique(components[pads])
        if len(pad_components) > 1:
            raise ValueError("domain does not connect all pads")
        component = (
            pad_components[0] if len(pad_components)
            else 1 + np.argmax(np.bincount(components[domain])[1:])
        )
        domain = components == component
    return domain, min(target, int(domain.sum()))


def _load_dimensions(problem, ndim):
    axes = problem.get("load_axes")
    if axes is None:
        axes = ()
    if isinstance(axes, (str, int)):
        axes = (axes,)
    dimensions = set()
    for axis in axes:
        if isinstance(axis, str):
            name = axis.lower().strip().lstrip("+-")
            axis = {"x": 0, "y": 1, "z": 2}.get(name, -1)
        if isinstance(axis, (int, np.integer)) and 0 <= axis < ndim:
            dimensions.add(axis)
    return dimensions


def _web_priority(coordinates, extent, spacing, span, bending_axes, section_index, weights):
    """Reserve shear paths between bending fibers in a section or plane."""
    web = np.zeros(len(coordinates))
    for axis in bending_axes:
        width_axes = [
            width for width in range(len(extent))
            if width not in (span, axis) and extent[width] > 1
        ]
        if width_axes:
            distance = np.zeros(len(coordinates))
            for width in width_axes:
                centers = np.bincount(
                    section_index, weights=coordinates[:, width], minlength=len(weights)
                ) / np.maximum(weights, 1)
                # Snap each section center to one grid plane even on even grids.
                distance += np.abs(coordinates[:, width] - np.rint(centers[section_index]))
        else:
            # A solid web would fill the planar section. Use diagonal braces
            # that reflect at its two outer fibers instead.
            depth = max(extent[axis] * spacing[axis], spacing[axis])
            run = (section_index - section_index.min()) * spacing[span]
            depth_position = depth - np.abs(run % (2 * depth) - depth)
            height = (coordinates[:, axis] - coordinates[:, axis].min()) * spacing[axis]
            distance = np.abs(height - depth_position) / max(spacing[span], spacing[axis])
        web = np.maximum(web, np.maximum(0.0, 1.0 - 0.5 * distance))
    return web


def _geometry_priority(domain, pads, spacing, problem, initialize=False):
    """Rank outer bending fibers by their leverage in each domain section."""
    coordinates = np.argwhere(domain)
    pad_coordinates = np.argwhere(pads)
    extent = np.ptp(coordinates, axis=0)
    loads = _load_dimensions(problem, domain.ndim)
    transverse = [axis for axis in range(domain.ndim) if axis not in loads and extent[axis]]
    if not transverse:
        transverse = list(range(domain.ndim))
    pad_extent = np.ptp(pad_coordinates, axis=0) if len(pad_coordinates) else extent
    span = max(transverse, key=lambda axis: ((pad_extent[axis] + 0.25 * extent[axis]) * spacing[axis]))
    bending_axes = sorted(axis for axis in loads - {span} if extent[axis]) or [
        axis for axis in range(domain.ndim) if axis != span and extent[axis]
    ]

    section_index = coordinates[:, span]
    weights = np.bincount(section_index, minlength=domain.shape[span])
    leverage = np.zeros(len(coordinates))
    for axis in bending_axes:
        positions = coordinates[:, axis] * spacing[axis]
        centers = np.bincount(section_index, weights=positions, minlength=len(weights))
        centers /= np.maximum(weights, 1)
        span_width = max(extent[axis] * spacing[axis] / 2, spacing[axis])
        leverage += ((positions - centers[section_index]) / span_width) ** 2

    bc_type = problem.get("bc_type")
    support_weight = 1.0
    if bc_type == "simply_supported" and pad_extent[span]:
        low, high = pad_coordinates[:, span].min(), pad_coordinates[:, span].max()
        overhang = np.maximum(0, np.maximum(low - section_index, section_index - high))
        support_weight = 1 / (1 + overhang / (high - low))
        leverage *= support_weight
    # A cantilever's larger end pad is a proxy for the fixed end.
    if bc_type == "cantilever" and pad_extent[span]:
        pad_span = pad_coordinates[:, span]
        low, high = pad_span.min(), pad_span.max()
        low_count, high_count = np.count_nonzero(pad_span == low), np.count_nonzero(pad_span == high)
        if low_count != high_count:
            position = np.clip((section_index - low) / (high - low), 0.0, 1.0)
            from_root = position if low_count > high_count else 1.0 - position
            leverage *= 1.0 - 0.6 * from_root

    fiber = leverage / max(len(bending_axes), 1)
    if initialize:
        web = _web_priority(coordinates, extent, spacing, span, bending_axes, section_index, weights)
        fiber = np.maximum(fiber, 0.9 * support_weight * web)
    priority = np.zeros(domain.shape)
    priority[tuple(coordinates.T)] = fiber
    if pads.any():
        distance = distance_transform_edt(~pads, sampling=spacing)
        pad_weight = 0.55 if initialize else 0.15
        priority += pad_weight * np.exp(-distance / (2 * np.min(spacing)))
    return priority


def _opposite_faces(domain, spacing):
    """Index the two face neighbors on each axis, with a sentinel outside the domain."""
    indices = np.arange(domain.size).reshape(domain.shape)
    indices = np.where(domain, indices, domain.size)
    faces = np.full((domain.ndim, 2, *domain.shape), domain.size, dtype=np.intp)
    for axis in range(domain.ndim):
        lower = [slice(None)] * domain.ndim
        upper = lower.copy()
        lower[axis] = slice(None, -1)
        upper[axis] = slice(1, None)
        lower, upper = tuple(lower), tuple(upper)
        faces[(axis, 0, *upper)] = indices[lower]
        faces[(axis, 1, *lower)] = indices[upper]
    weights = (np.min(spacing) / spacing)[:, None]
    return faces.reshape(domain.ndim, 2, -1), weights


def _exchange(mask, energy, domain, pads, graph, kernel, geometry, faces, weights,
              count, rng, age):
    """Reinforce two-sided paths and update local removal costs as cells disappear."""
    energy = np.where(mask & np.isfinite(energy), np.maximum(energy, 0), 0)
    # Normalize by sampled solid so a sparse, high-energy edge is still eligible
    # for reinforcement. Keep the occupied-cell energy in the removal estimate.
    mass = convolve(mask.astype(float), kernel, mode="constant")
    mean = convolve(energy, kernel, mode="constant") / np.maximum(mass, 1e-12)
    scale = np.mean(energy[mask])
    if scale > 0:
        mean = np.log1p(mean / scale)
        energy = np.log1p(energy / scale)
    coverage = mass / np.maximum(convolve(domain.astype(float), kernel, mode="constant"), 1e-12)
    add_score = mean * (0.65 + 0.35 * coverage) + 0.20 * geometry
    keep_score = 0.60 * energy + 0.40 * mean + 0.20 * geometry
    if age:
        noise = min(0.10, 0.025 * age)
        add_score += noise * rng.random(mask.shape)
        keep_score += noise * rng.random(mask.shape)
    add_score, keep_score = add_score.ravel(), keep_score.ravel()

    # Completing a pair of well-loaded flanks can create a continuous rib.
    # The weaker flank limits the bonus from an isolated energy hotspot.
    flank_energy = np.append(np.where(mask, mean, 0).ravel(), 0)
    paired_energy = np.minimum(flank_energy[faces[:, 0]], flank_energy[faces[:, 1]])
    add_score += (0.50 + 0.12 * min(age, 3)) * np.max(weights * paired_energy, axis=0)

    solid = np.append(mask.ravel(), False)
    frontier = {i for cell in np.flatnonzero(solid) for i in graph[cell] if not solid[i]}
    additions = sorted(frontier, key=lambda cell: (-add_score[cell], cell))[:count]
    solid[additions] = True
    candidates = np.flatnonzero(mask.ravel() & ~pads.ravel())
    candidate_faces = faces[:, :, candidates]
    eligible = np.ones(len(candidates), dtype=bool)
    removed = 0
    while removed < len(additions) and eligible.any():
        occupied = solid[candidate_faces]
        # A through path with few surrounding faces has fewer local alternatives.
        pair = np.max(weights * np.all(occupied, axis=1), axis=0)
        face_count = occupied.sum(axis=(0, 1))
        penalty = 0.45 * pair * mean.ravel()[candidates] / np.maximum(face_count - 1, 1)
        choice = np.argmin(np.where(eligible, keep_score[candidates] + penalty, np.inf))
        cell = candidates[choice]
        if _can_remove(solid, graph, cell):
            solid[cell] = False
            removed += 1
            # A new removal can change which previously blocked cells have a detour.
            eligible = solid[candidates].copy()
        else:
            eligible[choice] = False
    # All additions initially touched the incumbent, but an addition can become
    # a bridge during pruning. Roll back the batch if no full exchange exists.
    return solid[:-1].reshape(mask.shape) if removed == len(additions) else mask


def propose_design(request):
    domain = np.asarray(request["domain"], dtype=bool)
    pads = np.asarray(request["pads"], dtype=bool)
    domain, target = _working_domain(domain, pads, int(request["target"]))
    graph = _face_graph(domain)
    step = int(request["step"])
    problem = request["problem"]
    best = request["best"]
    spacing = np.broadcast_to(np.asarray(problem.get("spacing", 1.0), dtype=float), (domain.ndim,))
    geometry = _geometry_priority(domain, pads, spacing, problem, initialize=best is None)

    # Face-only filter avoids sharing sensitivity across disconnected corners.
    kernel = np.zeros((3,) * domain.ndim)
    kernel[(1,) * domain.ndim] = 1.0
    shortest_spacing = np.min(spacing)
    for axis, width in enumerate(spacing):
        offset = [1] * domain.ndim
        offset[axis] = 0
        weight = shortest_spacing / (2 * width)
        kernel[tuple(offset)] = weight
        offset[axis] = 2
        kernel[tuple(offset)] = weight

    rng = np.random.default_rng([int(request["seed"]), step])
    if best is None:
        density = convolve(domain.astype(float), kernel, mode="constant") / kernel.sum()
        priority = geometry + 0.35 * density + 0.03 * rng.random(domain.shape)
        mask = _connected_projection(domain, pads, target, priority, graph)
    else:
        mask = np.asarray(best["mask"], dtype=bool)
        faces, weights = _opposite_faces(domain, spacing)
        params = best.get("params")
        last_step = params[0] if isinstance(params, list) and params else step - 1
        age = max(0, step - int(last_step) - 1)
        # Back off after rejection, and keep moving once a proposal improves.
        count = max(1, round(0.07 * target / (1 + age)))
        energy = np.asarray(best["energy"], dtype=float)
        while count:
            proposal = _exchange(
                mask, energy, domain, pads, graph, kernel, geometry, faces, weights,
                count, rng, age,
            )
            if np.any(proposal != mask):
                mask = proposal
                break
            count //= 2
    return {"mask": mask.astype(int).tolist(), "params": [step]}
