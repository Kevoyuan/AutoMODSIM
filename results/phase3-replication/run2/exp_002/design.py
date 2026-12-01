"""Generate connected cantilever layouts and refine them using cell energy."""

import random

import numpy as np


def _component(start, cells, neighbors):
    seen = {start}
    pending = [start]
    while pending:
        for cell in neighbors[pending.pop()]:
            if cell in cells and cell not in seen:
                seen.add(cell)
                pending.append(cell)
    return seen


def propose_design(request):
    domain = np.asarray(request["domain"], dtype=bool)
    pads = set(map(tuple, np.argwhere(request["pads"])))
    cells = set(map(tuple, np.argwhere(domain)))
    target = int(request["target"])
    step = int(request["step"])
    rng = random.Random(int(request["seed"]) + 104729 * step)
    neighbors = {}
    for cell in sorted(cells):
        adjacent = []
        for axis in range(domain.ndim):
            for offset in (-1, 1):
                point = list(cell)
                point[axis] += offset
                point = tuple(point)
                if point in cells:
                    adjacent.append(point)
        neighbors[cell] = adjacent

    # Development cantilevers span axis 0 and bend primarily along axis 1.
    height = max(1, domain.shape[1] - 1)
    span = max(1, domain.shape[0] - 1)
    slices = {}
    for cell in sorted(cells):
        slices.setdefault(cell[0], []).append(cell[1])
    priority = {}
    for cell in sorted(cells):
        low, high = min(slices[cell[0]]), max(slices[cell[0]])
        fiber = abs(2 * cell[1] - low - high) / height
        moment = 1 - cell[0] / span
        if domain.ndim == 3:
            width = max(1, domain.shape[2] - 1)
            web = 1 - abs(2 * cell[2] - width) / width
        else:
            web = 1 - fiber
        priority[cell] = (
            (0.25 + moment) * fiber**2
            + (0.20 + 0.30 * (1 - moment)) * web
            + 0.012 * rng.random()
        )

    best = request.get("best")
    incumbent = set(map(tuple, np.argwhere(best["mask"]))) if best else set()
    if incumbent:
        raw = best.get("energy")
        energy = np.asarray(raw, dtype=float) if raw is not None else np.empty(0)
        if energy.size == domain.size:
            energy = energy.reshape(domain.shape)
        else:
            energy = np.zeros(domain.shape)
        values = {
            cell: float(energy[cell])
            for cell in incumbent
            if np.isfinite(energy[cell]) and energy[cell] > 0
        }
        free_values = [value for cell, value in values.items() if cell not in pads]
        scale = max(float(np.median(free_values)), 1e-30) if free_values else 1.0
        signal = {cell: np.log1p(value / scale) for cell, value in values.items()}

        occupied = incumbent.copy()
        frontier = {n for c in occupied for n in neighbors[c]} - occupied
        addition_priority = {}
        for cell in frontier:
            anchors = [n for n in neighbors[cell] if n in incumbent]
            free_anchors = [n for n in anchors if n not in pads]
            # Opposing faces on an axis can extend or reconnect a load path.
            axial_energy = [0.0] * domain.ndim
            for anchor in free_anchors or anchors:
                axis = next(i for i, coordinate in enumerate(cell) if coordinate != anchor[i])
                axial_energy[axis] += signal.get(anchor, 0.0) / 2
            addition_priority[cell] = priority[cell] + 0.45 * max(axial_energy)

        for cell in incumbent:
            # Measured sensitivity should dominate the initial beam prior.
            priority[cell] = 0.35 * priority[cell] + signal.get(cell, 0.0)

        if step <= 2:
            fraction = 0.035 if step <= 1 else 0.065
        else:
            fraction = 0.02
        batch = max(1, round(target * fraction))
        additions = sorted(
            frontier, key=lambda cell: (-addition_priority[cell], cell)
        )[:batch]
        occupied.update(additions)
        protected = pads | set(additions)
    else:
        occupied = _component(min(pads or cells), cells, neighbors)
        protected = pads

    # Remove low-value cells only when all remaining cells stay connected.
    for cell in sorted(occupied - protected, key=lambda cell: (priority[cell], cell)):
        if len(occupied) <= target:
            break
        occupied.remove(cell)
        if occupied and len(_component(min(occupied), occupied, neighbors)) != len(occupied):
            occupied.add(cell)
    if len(occupied) > target and incumbent:
        occupied = incumbent

    mask = np.zeros(domain.shape, dtype=int)
    for cell in occupied:
        mask[cell] = 1
    return {"mask": mask.tolist()}
