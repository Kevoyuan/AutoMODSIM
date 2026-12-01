"""Connectivity-preserving cellular beam design and local refinement."""

import math

import numpy as np


def _neighbors(shape, cells):
    graph = {}
    for cell in cells:
        adjacent = []
        for axis, size in enumerate(shape):
            for offset in (-1, 1):
                position = cell[axis] + offset
                if 0 <= position < size:
                    other = cell[:axis] + (position,) + cell[axis + 1:]
                    if other in cells:
                        adjacent.append(other)
        graph[cell] = tuple(adjacent)
    return graph


def _component(root, solid, graph):
    seen = {root}
    pending = [root]
    while pending:
        for neighbor in graph[pending.pop()]:
            if neighbor in solid and neighbor not in seen:
                seen.add(neighbor)
                pending.append(neighbor)
    return seen


def _peel(solid, target, fixed, graph, priority, surface_only=False):
    """Remove cells in priority order, retaining every solid connection."""
    while len(solid) > target:
        for cell in sorted(solid - fixed, key=lambda p: (priority[p], p)):
            if surface_only and len(graph[cell]) == 2 * len(cell) and all(
                n in solid for n in graph[cell]
            ):
                continue
            solid.remove(cell)
            adjacent = [n for n in graph[cell] if n in solid]
            if len(adjacent) == 1 or (
                adjacent and len(_component(adjacent[0], solid, graph)) == len(solid)
            ):
                break
            solid.add(cell)
        else:
            return False
    return True


def _beam_priority(cells, shape, spacing, seed):
    span = [(size - 1) * pitch for size, pitch in zip(shape, spacing)]
    axis = max(range(len(shape)), key=span.__getitem__)
    low = min(p[axis] for p in cells)
    length = max(p[axis] for p in cells) - low
    transverse = [i for i in range(len(shape)) if i != axis and shape[i] > 1]
    result = {}
    # Three bays with full-depth ribs. Shift the interior ribs slightly by seed.
    shift = (seed % 3 - 1) * 0.04
    for cell in cells:
        x = (cell[axis] - low) / max(length, 1)
        radius = max((abs(2 * cell[i] / (shape[i] - 1) - 1) for i in transverse), default=0.0)
        rib_distance = min(abs(x - rib) for rib in (0, 1 / 3 + shift, 2 / 3 + shift, 1))
        rib = math.exp(-0.5 * (rib_distance * max(length, 1) / 0.75) ** 2)
        result[cell] = 2.0 * radius**2 + 1.8 * rib + 0.2 * (1 - x) * radius
    return result


def _energies(best, shape, solid):
    raw = best.get("energy")
    if raw is None:
        return {p: 0.0 for p in solid}
    energy = np.asarray(raw, dtype=float)
    if energy.shape == shape:
        pass
    elif energy.ndim == len(shape) + 1 and energy.shape[1:] == shape:
        energy = energy.mean(axis=0)
    elif energy.size == math.prod(shape):
        energy = energy.reshape(shape)
    else:
        return {p: 0.0 for p in solid}
    values = {p: max(0.0, float(energy[p])) if np.isfinite(energy[p]) else 0.0 for p in solid}
    scale = float(np.quantile(list(values.values()), 0.8)) or max(values.values()) or 1.0
    return {p: math.log1p(value / scale) for p, value in values.items()}


def _distributed_exchange(incumbent, pads, graph, geometry, energy, target, step, seed):
    """Fill stressed gaps with spatially separated, small exchanges."""
    frontier = {n for p in incumbent for n in graph[p] if n not in incumbent}
    priority = {}
    for cell in frontier:
        neighbors = [n for n in graph[cell] if n in incumbent]
        opposite_energy = [
            min(energy[n], energy[opposite])
            for n in neighbors
            if (opposite := tuple(2 * c - v for c, v in zip(cell, n))) in incumbent
        ]
        priority[cell] = (
            max(energy[n] for n in neighbors)
            + 0.65 * max(opposite_energy, default=0.0)
            + 0.15 * geometry[cell]
        )

    # Try progressively smaller moves around the controller's retained design.
    count = max(1, round(target * (0.03 / (step - 1))))
    skip = sum(max(1, round(target * (0.03 / j))) for j in range(1, step - 1))
    skip = min(skip, max(0, len(frontier) - count))
    rng = np.random.default_rng(seed % (2**32))
    tie = {cell: rng.random() for cell in sorted(frontier)}
    added = set()
    for rank in range(min(skip + count, len(frontier))):
        cell = max(frontier, key=lambda p: (priority[p], tie[p]))
        frontier.remove(cell)
        if rank >= skip:
            added.add(cell)
        for neighbor in graph[cell]:
            if neighbor in frontier:
                priority[neighbor] -= 0.75

    solid = incumbent | added
    removal = {p: energy.get(p, 0.0) + 0.30 * geometry[p] for p in solid}
    if _peel(solid, target, pads | added, graph, removal, surface_only=True):
        return solid
    return incumbent


def propose_design(request):
    domain = np.asarray(request["domain"], dtype=bool)
    pads = {tuple(p) for p in np.argwhere(request["pads"])}
    cells = {tuple(p) for p in np.argwhere(domain)}
    target = int(request["target"])
    graph = _neighbors(domain.shape, cells)
    if not cells or target < 1 or not pads <= cells or len(pads) > target:
        raise ValueError("No nonempty design satisfies the domain, pads and target")
    if pads:
        cells = _component(min(pads), cells, graph)
        if not pads <= cells:
            raise ValueError("Mandatory pads lie in disconnected domain components")
    else:
        remaining = set(cells)
        largest = set()
        while remaining:
            component = _component(min(remaining), remaining, graph)
            if len(component) > len(largest):
                largest = component
            remaining -= component
        cells = largest
    target = min(target, len(cells))
    problem = request["problem"]
    spacing = problem.get("spacing", 1.0)
    if np.isscalar(spacing):
        spacing = [spacing] * domain.ndim
    seed = int(request["seed"])
    step = int(request["step"])
    geometry = _beam_priority(cells, domain.shape, spacing, seed)
    best = request.get("best")
    incumbent = {tuple(p) for p in np.argwhere(best["mask"])} if best else set()
    if incumbent and pads <= incumbent <= cells and len(incumbent) <= target and (
        len(_component(min(incumbent), incumbent, graph)) == len(incumbent)
    ):
        solid = set(incumbent)
        energy = _energies(best, domain.shape, incumbent)
        if step >= 2:
            solid = _distributed_exchange(
                incumbent, pads, graph, geometry, energy, target, step, seed
            )
        else:
            exchange = max(1, round(target * 0.025))
            frontier = {n for p in incumbent for n in graph[p] if n not in incumbent}
            add_priority = {}
            for cell in frontier:
                adjacent = [n for n in graph[cell] if n in incumbent]
                bridges = sum(
                    tuple(2 * c - v for c, v in zip(cell, n)) in incumbent for n in adjacent
                ) / 2
                add_priority[cell] = (
                    sum(energy[n] for n in adjacent) / len(adjacent)
                    + 0.30 * geometry[cell] + 0.35 * bridges
                )
            added = set(sorted(frontier, key=lambda p: (-add_priority[p], p))[:exchange])
            solid.update(added)
            removal = {p: energy.get(p, 0.0) + 0.30 * geometry[p] for p in solid}
            if not _peel(solid, target, pads | added, graph, removal, surface_only=True):
                solid = incumbent
    else:
        solid = set(cells)
        if not _peel(solid, target, pads, graph, geometry):
            raise ValueError("Could not construct a connected pad-preserving seed at target")

    mask = np.zeros(domain.shape, dtype=np.uint8)
    for cell in solid:
        mask[cell] = 1
    return {"mask": mask.tolist()}
