import math
import random

import numpy as np


def connected(cells, neighbors, start=None):
    if not cells:
        return set()
    seen = {min(cells) if start is None else start}
    stack = list(seen)
    while stack:
        for cell in neighbors[stack.pop()]:
            if cell in cells and cell not in seen:
                seen.add(cell)
                stack.append(cell)
    return seen


def propose_design(request):
    domain = np.asarray(request["domain"], dtype=bool)
    pads = set(map(tuple, np.argwhere(request["pads"])))
    target = int(request["target"])
    step = int(request["step"])
    rng = random.Random(int(request["seed"]) + 104729 * step)
    cells = set(map(tuple, np.argwhere(domain)))
    neighbors = {}
    for cell in sorted(cells):
        adjacent = []
        for axis in range(domain.ndim):
            for direction in (-1, 1):
                other = list(cell)
                other[axis] += direction
                other = tuple(other)
                if other in cells:
                    adjacent.append(other)
        neighbors[cell] = tuple(adjacent)

    if pads - cells or not cells or target < max(1, len(pads)):
        raise ValueError("Domain, pads and target cannot contain a feasible solid")
    cells = connected(cells, neighbors, min(pads or cells))
    if not pads <= cells:
        raise ValueError("Pads lie in separate domain components")
    target = min(target, len(cells))

    first = min(cell[0] for cell in cells)
    last = max(cell[0] for cell in cells)
    reverse = sum(cell[0] == last for cell in pads) > sum(
        cell[0] == first for cell in pads
    )
    center = (domain.shape[1] - 1) / 2
    taper = 0.63 if domain.ndim == 3 else 0.46
    if step >= 2:
        taper += 0.14

    priority = {}
    for cell in sorted(cells):
        span = (cell[0] - first) / max(1, last - first)
        if reverse:
            span = 1 - span
        height = abs(cell[1] - center) / (center + 0.5)
        # Keep outer fibers continuous and soften the groove near both pads.
        interior = math.sin(math.pi * span)
        centerline = 0.23 * (1 - height) ** 4
        value = (1 - taper * span) * (0.50 + height**2 + centerline)
        value -= 0.32 * interior * (1 - height)
        if domain.ndim == 3:
            width_center = (domain.shape[2] - 1) / 2
            width = abs(cell[2] - width_center) / (width_center + 0.5)
            value -= 0.22 * interior * width * (1 - height)
        priority[cell] = value + rng.uniform(-0.006, 0.006)

    best = request.get("best")
    solid = cells.copy()
    added = set()
    if best and step > 0:
        incumbent = set(map(tuple, np.argwhere(best["mask"])))
        if pads <= incumbent <= cells and incumbent and connected(incumbent, neighbors) == incumbent:
            solid = incumbent.copy()
            energy = np.asarray(best.get("energy"), dtype=float)
            if energy.size == domain.size:
                energy = energy.reshape(domain.shape)
                raw = {cell: max(0.0, float(energy[cell])) for cell in sorted(incumbent)}
                scale = max(sum(raw.values()) / len(raw), 1e-30)
                measured = {cell: math.log1p(value / scale) for cell, value in raw.items()}
                # Spread sensitivity across interfaces so adjacent void cells
                # compete with exposed low-energy material.
                field = {cell: measured.get(cell, 0.0) for cell in cells}
                for _ in range(2):
                    field = {
                        cell: 0.5 * field[cell] + 0.5 * sum(
                            field[other] for other in neighbors[cell]
                        ) / max(1, len(neighbors[cell]))
                        for cell in cells
                    }
                weight = 0.70 if step != 2 else 0.32
                for cell in cells:
                    priority[cell] += weight * (field[cell] + 0.25 * measured.get(cell, 0))
            swaps = min(len(cells) - len(solid), max(1, target // (8 + 4 * step)))
            for _ in range(max(target - len(solid), swaps)):
                frontier = {other for cell in solid for other in neighbors[cell]} - solid
                if not frontier:
                    break
                addition = max(frontier, key=lambda cell: (priority[cell], cell))
                solid.add(addition)
                added.add(addition)

    for cell in sorted(solid - pads, key=lambda cell: (cell in added, priority[cell], cell)):
        if len(solid) <= target:
            break
        solid.remove(cell)
        if not solid or connected(solid, neighbors) != solid:
            solid.add(cell)

    if len(solid) > target:
        raise ValueError("Connected erosion could not reach the requested target")
    mask = np.zeros(domain.shape, dtype=np.uint8)
    for cell in solid:
        mask[cell] = 1
    return {"mask": mask.tolist()}

