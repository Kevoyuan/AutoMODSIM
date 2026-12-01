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


def _bridge_value(cell, occupied, signal, axes):
    """Reward an occupied face pair that can carry load through this cell."""
    value = 0.0
    for axis in range(axes):
        before, after = list(cell), list(cell)
        before[axis] -= 1
        after[axis] += 1
        before, after = tuple(before), tuple(after)
        if before in occupied and after in occupied:
            value += 1.0 + min(signal.get(before, 0.0), signal.get(after, 0.0))
    return value


def _bridge_refinement(incumbent, pads, neighbors, priority, signal, target, batch):
    occupied = incumbent.copy()
    frontier = {n for cell in incumbent for n in neighbors[cell]} - incumbent
    additions = set()
    for _ in range(min(batch, len(frontier))):
        cell = max(sorted(frontier), key=lambda c: (
            priority[c] + 0.18 * _bridge_value(c, occupied, signal, 3)
        ))
        frontier.remove(cell)
        occupied.add(cell)
        additions.add(cell)

    removable = occupied - pads - additions
    while len(occupied) > target and removable:
        cell = min(sorted(removable), key=lambda c: (
            priority[c] + 0.18 * _bridge_value(c, occupied, signal, 3)
        ))
        removable.remove(cell)
        occupied.remove(cell)
        if len(_component(min(occupied), occupied, neighbors)) != len(occupied):
            occupied.add(cell)
    return occupied if len(occupied) <= target else incumbent


def _axial_pair_refinement(incumbent, pads, neighbors, priority, signal, target):
    """Test a two-cell extension of an axial rib as a single move."""
    frontier = {n for c in incumbent for n in neighbors[c]} - incumbent
    pairs = set()
    for x, y, z in frontier:
        for offset in (-1, 1):
            other = (x + offset, y, z)
            if other in neighbors and other not in incumbent:
                pairs.add(tuple(sorted(((x, y, z), other))))

    def rank(pair):
        first, last = pair
        ends = ((first[0] - 1, first[1], first[2]),
                (last[0] + 1, last[1], last[2]))
        occupied = incumbent.union(pair)
        continuation = sum(1 + signal.get(c, 0.0) for c in ends if c in incumbent)
        score = sum(priority[c] + 0.18 * _bridge_value(c, occupied, signal, 3)
                    for c in pair)
        return score + 0.3 * continuation

    for pair in sorted(sorted(pairs), key=rank, reverse=True):
        occupied = incumbent.union(pair)
        first, last = pair
        anchors = {(first[0] - 1, first[1], first[2]),
                   (last[0] + 1, last[1], last[2])}
        donors = incumbent - pads - anchors
        while len(occupied) > target and donors:
            removed = False
            for cell in sorted(sorted(donors), key=lambda c: (
                priority[c] + 0.18 * _bridge_value(c, occupied, signal, 3)
            )):
                occupied.remove(cell)
                if len(_component(first, occupied, neighbors)) == len(occupied):
                    donors.remove(cell)
                    removed = True
                    break
                occupied.add(cell)
            if not removed:
                break
        if len(occupied) <= target:
            return occupied
    return incumbent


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
        values = {cell: max(0.0, float(energy[cell])) for cell in incumbent}
        scale = max(np.median(list(values.values())), 1e-30)
        signal = {cell: np.log1p(value / scale) for cell, value in values.items()}
        for cell in sorted(cells):
            local = [signal[n] for n in neighbors[cell] if n in signal]
            inferred = sum(local) / len(local) if local else 0.0
            priority[cell] += 0.22 * signal.get(cell, inferred)
        batch = max(1, round(target * (0.035 if step % 2 else 0.075)))
        if domain.ndim == 3 and step >= 4:
            occupied = _axial_pair_refinement(
                incumbent, pads, neighbors, priority, signal, target
            )
            protected = pads
        elif domain.ndim == 3:
            occupied = _bridge_refinement(
                incumbent, pads, neighbors, priority, signal, target, batch
            )
            protected = pads
        else:
            occupied = incumbent.copy()
            frontier = {n for c in occupied for n in neighbors[c]} - occupied
            additions = sorted(frontier, key=priority.__getitem__, reverse=True)[:batch]
            occupied.update(additions)
            protected = pads | set(additions)
    else:
        occupied = _component(min(pads or cells), cells, neighbors)
        protected = pads

    # Remove low-value cells only when all remaining cells stay connected.
    for cell in sorted(occupied - protected, key=priority.__getitem__):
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
