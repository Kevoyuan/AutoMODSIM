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


def _continuation(cell, solid, graph, energy):
    """Estimate load-path support from solid cells on either side."""
    adjacent = [n for n in graph[cell] if n in solid]
    pairs = [
        min(energy[n], energy[opposite])
        for n in adjacent
        if (opposite := tuple(2 * c - v for c, v in zip(cell, n))) in solid
    ]
    peak = max((energy[n] for n in adjacent), default=0.0)
    return 0.35 * peak + max(pairs, default=0.0)


def _bridge_exchange(incumbent, pads, graph, geometry, energy, target):
    """Reinforce two stressed faces with a connected pair of void cells."""
    frontier = {n for p in incumbent for n in graph[p] if n not in incumbent}
    contacts = {p: set(graph[p]) & incumbent for p in frontier}
    bridges = []
    for cell in frontier:
        for other in graph[cell]:
            if other <= cell or other not in frontier:
                continue
            left = contacts[cell] - contacts[other]
            right = contacts[other] - contacts[cell]
            if not left or not right:
                continue
            anchor = max(left, key=lambda p: (energy[p], p))
            opposite = max(right, key=lambda p: (energy[p], p))
            strength = min(energy[anchor], energy[opposite])
            strength += 0.15 * (geometry[cell] + geometry[other]) / 2
            bridges.append((-strength, cell, other, anchor, opposite))

    priority = {
        p: energy[p] + 0.30 * geometry[p] + 0.5 * _continuation(
            p, incumbent, graph, energy
        )
        for p in incumbent
    }
    for _, cell, other, anchor, opposite in sorted(bridges):
        added = {cell, other}
        solid = incumbent | added
        fixed = pads | added | {anchor, opposite}
        if _peel(solid, target, fixed, graph, {**priority, cell: 0.0, other: 0.0},
                 surface_only=True):
            return solid
    return incumbent


def _path_exchange(incumbent, pads, graph, geometry, energy, target, step, seed,
                   best_params):
    """Try a single-cell exchange, alternating ranked additions and removals."""
    frontier = {n for p in incumbent for n in graph[p] if n not in incumbent}
    rng = np.random.default_rng(seed % (2**32))
    tie = {cell: rng.random() for cell in sorted(frontier)}
    additions = sorted(
        frontier,
        key=lambda p: (-(_continuation(p, incumbent, graph, energy)
                         + 0.15 * geometry[p]), tie[p]),
    )
    removals = {
        p: energy[p] + 0.30 * geometry[p] + 0.5 * _continuation(
            p, incumbent, graph, energy
        )
        for p in incumbent
    }

    # Recompute from the top after an accepted swap. While the incumbent is
    # unchanged, vary one side of the swap at a time.
    accepted_step = best_params.get("path_exchange_step", 1)
    if not isinstance(accepted_step, int) or not 1 <= accepted_step < step:
        accepted_step = 1
    addition_rank, removal_rank = divmod(step - accepted_step - 1, 2)
    if additions:
        start = min(addition_rank, len(additions) - 1)
        for cell in additions[start:] + additions[:start]:
            solid = incumbent | {cell}
            if len(solid) <= target:
                return solid
            # Keep the new cell attached to a pre-existing load path even if
            # the removed cell supplied one of its original connections.
            neighbors = set(graph[cell]) & incumbent
            fixed = pads | {cell}
            if len(neighbors) == 1:
                fixed |= neighbors
            priority = {**removals, cell: 0.0}
            if not _peel(solid, target, fixed, graph, priority, surface_only=True):
                continue
            if removal_rank:
                removed = incumbent - solid
                alternate = incumbent | {cell}
                if _peel(alternate, target, fixed | removed, graph, priority, surface_only=True):
                    return alternate
            return solid
    return incumbent


def _planar_exchange(incumbent, pads, graph, geometry, energy, target, step,
                     best_params, shape, spacing):
    """Rank complete swaps by longitudinal support and material removal cost."""
    span_axis = max(range(2), key=lambda axis: (shape[axis] - 1) * spacing[axis])
    frontier = {n for p in incumbent for n in graph[p] if n not in incumbent}
    boundary = {
        p for p in incumbent - pads
        if len(graph[p]) < 4 or any(n not in incumbent for n in graph[p])
    }
    removal_cost = {
        p: energy[p] + 0.30 * geometry[p]
        + 0.5 * _continuation(p, incumbent, graph, energy)
        for p in boundary
    }

    def support(cell, solid):
        contacts = [n for n in graph[cell] if n in solid]
        axial = [energy[n] for n in contacts if n[span_axis] != cell[span_axis]]
        peak = max((energy[n] for n in contacts), default=0.0)
        # A two-sided longitudinal contact can continue a bending fiber.
        return 0.35 * peak + 0.5 * sum(axial) + 0.20 * geometry[cell]

    # Reuse the connectivity check across all additions. When a removal splits
    # the incumbent, an addition may still connect the resulting components.
    candidates = []
    removals = [None] if len(incumbent) < target else sorted(boundary)
    for removed in removals:
        remaining = incumbent if removed is None else incumbent - {removed}
        connected = bool(remaining) and (
            len(_component(min(remaining), remaining, graph)) == len(remaining)
        )
        cost = removal_cost.get(removed, 0.0)
        for added in frontier:
            if remaining and not any(n in remaining for n in graph[added]):
                continue
            if not connected and len(_component(added, remaining | {added}, graph)) != len(remaining) + 1:
                continue
            candidates.append((cost - support(added, remaining), added, removed))

    accepted_step = best_params.get("path_exchange_step", 1)
    if not isinstance(accepted_step, int) or not 1 <= accepted_step < step:
        accepted_step = 1
    rank = step - accepted_step - 1
    # Explore the best swap at different sites while the incumbent is unchanged.
    sites = set()
    for _, added, removed in sorted(candidates):
        if added in sites:
            continue
        if len(sites) == rank:
            remaining = incumbent if removed is None else incumbent - {removed}
            return remaining | {added}
        sites.add(added)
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
    params = {}
    best = request.get("best")
    incumbent = {tuple(p) for p in np.argwhere(best["mask"])} if best else set()
    if incumbent and pads <= incumbent <= cells and len(incumbent) <= target and (
        len(_component(min(incumbent), incumbent, graph)) == len(incumbent)
    ):
        solid = set(incumbent)
        energy = _energies(best, domain.shape, incumbent)
        best_params = best.get("params")
        if not isinstance(best_params, dict):
            best_params = {}
        if step >= 2:
            if domain.ndim == 2:
                solid = _planar_exchange(
                    incumbent, pads, graph, geometry, energy, target, step,
                    best_params, domain.shape, spacing,
                )
            else:
                if step >= 4:
                    solid = _bridge_exchange(incumbent, pads, graph, geometry, energy, target)
                if solid == incumbent:
                    solid = _path_exchange(
                        incumbent, pads, graph, geometry, energy, target, step,
                        seed, best_params,
                    )
            if solid != incumbent:
                params["path_exchange_step"] = step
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
    return {"mask": mask.tolist(), **({"params": params} if params else {})}
