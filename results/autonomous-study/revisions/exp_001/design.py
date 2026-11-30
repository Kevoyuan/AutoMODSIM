from collections import deque
from itertools import product
import math
import random

import numpy as np


def _reachable(start, cells, neighbors):
    seen = {start}
    queue = deque([start])
    while queue:
        for cell in neighbors[queue.popleft()]:
            if cell in cells and cell not in seen:
                seen.add(cell)
                queue.append(cell)
    return seen


def propose_design(request):
    domain = np.asarray(request["domain"], dtype=bool)
    pads = set(map(tuple, np.argwhere(request["pads"])))
    target = int(request["target"])
    step = int(request["step"])
    rng = random.Random(f'{request["seed"]}:{step}')
    cells = set(map(tuple, np.argwhere(domain)))
    if not cells or target < 1 or not pads <= cells or len(pads) > target:
        raise ValueError("Invalid domain, pads, or volume limit")

    offsets = [(axis, delta) for axis, delta in product(range(domain.ndim), (-1, 1))]
    neighbors = {}
    for cell in sorted(cells):
        adjacent = []
        for axis, delta in offsets:
            other = cell[:axis] + (cell[axis] + delta,) + cell[axis + 1:]
            if other in cells:
                adjacent.append(other)
        neighbors[cell] = adjacent

    start = min(pads or cells)
    component = _reachable(start, cells, neighbors)
    if not pads <= component:
        raise ValueError("Pads are in distinct face-connected domain components")

    span_axis = max(range(domain.ndim), key=lambda axis: domain.shape[axis])
    bend_axis = next((axis for axis in (1, 0) if axis < domain.ndim and axis != span_axis), span_axis)
    width_axes = [axis for axis in range(domain.ndim) if axis not in (span_axis, bend_axis)]

    def transverse_position(cell, axis):
        return abs(2 * cell[axis] - (domain.shape[axis] - 1)) / max(domain.shape[axis] - 1, 1)

    support = min(cell[span_axis] for cell in (pads or component))
    prior = {}
    for cell in sorted(component):
        depth = transverse_position(cell, bend_axis)
        width = max((transverse_position(cell, axis) for axis in width_axes), default=0.0)
        distance = abs(cell[span_axis] - support) / max(domain.shape[span_axis] - 1, 1)
        # Keep outer bending fibers and a central shear path across the span.
        prior[cell] = (
            (1 - 0.4 * distance) * depth**2
            + 0.35 * (1 - depth) * (1 - width)
            - 0.2 * width
            + rng.uniform(-0.035, 0.035)
        )

    def remove_one(solid, priority, protected):
        for cell in sorted(solid - protected - {start}, key=lambda cell: (priority[cell], cell)):
            solid.remove(cell)
            if len(_reachable(start, solid, neighbors)) == len(solid):
                return cell
            solid.add(cell)
        return None

    best = request.get("best")
    incumbent = set(map(tuple, np.argwhere(best["mask"]))) if best else set()
    if (
        start in incumbent and pads <= incumbent <= component
        and len(incumbent) <= target
        and len(_reachable(start, incumbent, neighbors)) == len(incumbent)
    ):
        solid = incumbent.copy()
        try:
            energy = np.asarray(best.get("energy"), dtype=float)
            if energy.size == domain.size:
                energy = energy.reshape(domain.shape)
            else:
                energy = np.zeros(domain.shape)
        except (TypeError, ValueError):
            energy = np.zeros(domain.shape)
        values = {
            cell: float(energy[cell]) if math.isfinite(energy[cell]) and energy[cell] > 0 else 0.0
            for cell in sorted(incumbent)
        }
        positive = sorted(value for value in values.values() if value > 0)
        scale = positive[len(positive) // 2] if positive else 1.0

        def signal(cell):
            nearby = [values[other] for other in neighbors[cell] if other in values]
            average = sum(nearby) / len(nearby) if nearby else 0.0
            estimate = (values[cell] + average) / 2 if cell in values else average
            return math.log1p(estimate / scale)

        add_priority = {cell: prior[cell] + 0.65 * signal(cell) for cell in sorted(component - incumbent)}
        drop_priority = {cell: prior[cell] + 0.85 * signal(cell) for cell in sorted(incumbent)}
        added = set()
        swaps = 0
        # Vary batch size so repeated feedback from the same incumbent explores different moves.
        batch = max(1, round(target * (0.025 + 0.02 * ((step - 1) % 4))))
        for _ in range(batch):
            frontier = {
                other for cell in solid for other in neighbors[cell]
                if other in add_priority and other not in solid
            }
            if not frontier:
                break
            for cell in sorted(frontier, key=lambda cell: (-add_priority[cell], cell)):
                solid.add(cell)
                if len(solid) <= target:
                    added.add(cell)
                    break
                removed = remove_one(solid, drop_priority, pads | added | {cell})
                if removed is not None:
                    added.add(cell)
                    swaps += 1
                    break
                solid.remove(cell)
            else:
                break
        params = {"phase": "exchange", "swaps": swaps}
    else:
        solid = component.copy()
        while len(solid) > target:
            if remove_one(solid, prior, pads) is None:
                raise ValueError("Connected trimming could not reach the volume limit")
        params = {"phase": "trim"}

    mask = np.zeros(domain.shape, dtype=int)
    for cell in solid:
        mask[cell] = 1
    return {"mask": mask.tolist(), "params": params}
