"""Connected cantilever layouts with incumbent-guided material exchange."""

from collections import deque
from itertools import product

import numpy as np


def _component(start, cells, neighbors):
    seen = {start}
    queue = deque([start])
    while queue:
        for cell in neighbors[queue.popleft()]:
            if cell in cells and cell not in seen:
                seen.add(cell)
                queue.append(cell)
    return seen


def _bending_priority(domain, spacing, step):
    coordinates = np.argwhere(domain)
    low = coordinates.min(axis=0)
    high = coordinates.max(axis=0)
    extent = (high - low) * spacing
    span = int(np.argmax(extent))
    transverse = [axis for axis in range(domain.ndim) if axis != span]
    bend = 1 if 1 in transverse else transverse[0]
    relative = (coordinates - low) / np.maximum(high - low, 1)
    lever = 1 - relative[:, span]
    outer = np.abs(2 * relative[:, bend] - 1)
    # A shear floor retains material where bending moment is small.
    shear_floor = (0.32, 0.18, 0.48)[step % 3]
    priority = shear_floor * (1 - outer) + lever**1.5 * (0.3 + outer**2)
    for axis in transverse:
        if axis != bend:
            priority += 0.10 * (1 - np.abs(2 * relative[:, axis] - 1))
    result = np.zeros(domain.shape)
    result[tuple(coordinates.T)] = priority
    return result.ravel()


def propose_design(request):
    domain = np.asarray(request["domain"], dtype=bool)
    pads = np.asarray(request["pads"], dtype=bool)
    target = int(request["target"])
    step = int(request["step"])
    cells = set(map(int, np.flatnonzero(domain)))
    mandatory = set(map(int, np.flatnonzero(pads)))
    if not cells or not mandatory <= cells or len(mandatory) > target or target < 1:
        raise ValueError("Domain, pads and target cannot form a feasible solid")

    indices = np.arange(domain.size).reshape(domain.shape)
    neighbors = {}
    for point in product(*(range(size) for size in domain.shape)):
        cell = int(indices[point])
        if cell not in cells:
            continue
        adjacent = []
        for axis, size in enumerate(domain.shape):
            for direction in (-1, 1):
                offset = point[axis] + direction
                if 0 <= offset < size:
                    neighbor = int(indices[point[:axis] + (offset,) + point[axis + 1:]])
                    if neighbor in cells:
                        adjacent.append(neighbor)
        neighbors[cell] = adjacent

    spacing = np.asarray(request["problem"].get("spacing", 1.0), dtype=float)
    priority = _bending_priority(domain, spacing, step)
    rng = np.random.default_rng([int(request["seed"]), step])
    priority += rng.uniform(0, 0.025, domain.size)
    best = request.get("best")
    energy = None
    if best is not None and best.get("energy") is not None:
        values = np.asarray(best["energy"], dtype=float)
        if values.size == domain.size:
            values = values.ravel()
            positive = values[np.isfinite(values) & (values > 0)]
            if positive.size:
                energy = np.zeros(domain.size)
                valid = np.isfinite(values) & (values > 0)
                energy[valid] = np.log1p(values[valid] / np.median(positive))

    if energy is None:
        if mandatory:
            solid = _component(min(mandatory), cells, neighbors)
            if not mandatory <= solid:
                raise ValueError("Pads are disconnected within the domain")
        else:
            remaining = cells.copy()
            solid = set()
            while remaining:
                component = _component(min(remaining), remaining, neighbors)
                remaining -= component
                if len(component) > len(solid):
                    solid = component
        while len(solid) > target:
            # Try exposed low-priority cells first and keep the solid connected.
            def removal_cost(cell):
                degree = sum(neighbor in solid for neighbor in neighbors[cell])
                return priority[cell] + 0.12 * degree, cell

            for cell in sorted(solid - mandatory, key=removal_cost):
                candidate = solid - {cell}
                if len(_component(min(candidate), candidate, neighbors)) == len(candidate):
                    solid = candidate
                    break
            else:
                raise ValueError("Connected erosion cannot reach the requested target")
        exchanges = 0
    else:
        solid = set(map(int, np.flatnonzero(best["mask"])))
        original = solid.copy()
        exchanges = 0
        # Freeze the sensitivity field during this proposal. Newly placed cells
        # have no measured energy and cannot be removed in the same proposal.
        exchange_limit = max(1, target * (3 + 2 * (step % 3)) // 100)
        for _ in range(exchange_limit):
            frontier = {
                neighbor for cell in solid for neighbor in neighbors[cell]
                if neighbor not in solid and neighbor not in original
            }
            if not frontier:
                break

            def addition_value(cell):
                local = [energy[n] for n in neighbors[cell] if n in original and n in solid]
                return priority[cell] + 0.85 * sum(local) / max(1, len(local)), -cell

            added = max(frontier, key=addition_value)
            expanded = solid | {added}
            if len(expanded) <= target:
                solid = expanded
                continue
            removable = (solid & original) - mandatory
            for removed in sorted(removable, key=lambda cell: (
                priority[cell] + 1.4 * energy[cell], cell
            )):
                candidate = expanded - {removed}
                if len(_component(added, candidate, neighbors)) == len(candidate):
                    solid = candidate
                    exchanges += 1
                    break
            else:
                break

    mask = np.zeros(domain.size, dtype=int)
    mask[list(solid)] = 1
    return {"mask": mask.reshape(domain.shape).tolist(), "params": {"exchanges": exchanges}}
