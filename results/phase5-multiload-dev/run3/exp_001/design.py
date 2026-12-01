"""Generate connected beam layouts and refine them using incumbent cell energies."""

from itertools import product
import math
import random


def _grid(shape):
    return product(*(range(size) for size in shape))


def _shape(values):
    return (len(values),) + (_shape(values[0]) if isinstance(values[0], list) else ())


def _value(values, cell):
    for index in cell:
        values = values[index]
    return values


def _encode(solid, shape, prefix=()):
    if not shape:
        return int(prefix in solid)
    return [_encode(solid, shape[1:], prefix + (i,)) for i in range(shape[0])]


def _component(start, solid, neighbors):
    seen = {start}
    pending = [start]
    for cell in pending:
        for other in neighbors[cell]:
            if other in solid and other not in seen:
                seen.add(other)
                pending.append(other)
    return seen


def _trim(solid, pads, target, neighbors, priority):
    """Peel low-priority surface cells while preserving every connection."""
    root = min(pads) if pads else None
    order = sorted(solid - pads, key=lambda cell: (priority[cell], cell))
    dimension = len(order[0]) if order else 0
    while len(solid) > target:
        for cell in order:
            if cell not in solid:
                continue
            degree = sum(other in solid for other in neighbors[cell])
            if degree == 2 * dimension:
                continue
            solid.remove(cell)
            if degree <= 1 or len(_component(root or min(solid), solid, neighbors)) == len(solid):
                break
            solid.add(cell)
        else:
            return False
    return True


def _pad_paths(domain, pads, neighbors, priority):
    """Connect pads by shortest face paths, preferring stronger cells on ties."""
    solid = {min(pads or domain)}
    for pad in sorted(pads):
        if pad in solid:
            continue
        pending = [pad]
        parent = {pad: None}
        for cell in pending:
            if cell in solid:
                while cell is not None:
                    solid.add(cell)
                    cell = parent[cell]
                break
            for other in sorted(neighbors[cell], key=lambda c: (-priority[c], c)):
                if other not in parent:
                    parent[other] = cell
                    pending.append(other)
    return solid


def _energy_map(values, shape, occupied):
    if values is None:
        return {}
    try:
        if _shape(values) != shape:
            cells = list(_grid(shape))
            if len(values) == len(cells):
                pairs = zip(cells, values)
            elif len(values) == len(occupied):
                pairs = zip(sorted(occupied), values)
            else:
                return {}
        else:
            pairs = ((cell, _value(values, cell)) for cell in occupied)
        result = {cell: float(value) for cell, value in pairs if cell in occupied}
    except (IndexError, TypeError, ValueError):
        return {}
    return {cell: value for cell, value in result.items() if math.isfinite(value) and value >= 0}


def propose_design(request):
    domain_values = request["domain"]
    shape = _shape(domain_values)
    domain = {cell for cell in _grid(shape) if _value(domain_values, cell)}
    pads = {cell for cell in domain if _value(request["pads"], cell)}
    target = min(int(request["target"]), len(domain))
    step = int(request["step"])
    rng = random.Random((int(request["seed"]) << 16) + step)
    neighbors = {}
    for cell in sorted(domain):
        adjacent = []
        for axis in range(len(shape)):
            for offset in (-1, 1):
                other = cell[:axis] + (cell[axis] + offset,) + cell[axis + 1:]
                if other in domain:
                    adjacent.append(other)
        neighbors[cell] = adjacent

    spacing = request.get("problem", {}).get("spacing", 1)
    if isinstance(spacing, (int, float)):
        spacing = [spacing] * len(shape)
    longitudinal = max(range(len(shape)), key=lambda axis: shape[axis] * spacing[axis])
    transverse = [axis for axis in range(len(shape)) if axis != longitudinal]
    geometry = {}
    for cell in neighbors:
        offsets = [
            abs(2 * cell[axis] / max(1, shape[axis] - 1) - 1)
            for axis in transverse
        ]
        x = cell[longitudinal] / max(1, shape[longitudinal] - 1)
        # Outer fibers carry bending. Preserve end cross sections to couple them
        # to the pads, and favor a continuous central web in three dimensions.
        bending = sum(offset ** 2 for offset in offsets) / max(1, len(offsets))
        end = abs(2 * x - 1) ** 6
        web = 0.35 * (1 - min(offsets)) ** 4 if len(offsets) > 1 else 0
        geometry[cell] = bending + 0.9 * end + web

    best = request.get("best")
    if best:
        occupied = {cell for cell in domain if _value(best["mask"], cell)}
        energy = _energy_map(best.get("energy"), shape, occupied)
        positive = sorted(value for value in energy.values() if value > 0)
        if positive:
            scale = positive[len(positive) // 2]
            signal = {cell: math.log1p(value / scale) for cell, value in energy.items()}
            priority = {}
            for cell in neighbors:
                local = [signal[other] for other in neighbors[cell] if other in signal]
                mean = sum(local) / len(local) if local else 0
                # For voids, extrapolate from their solid face neighbors and
                # discount isolated contacts, which tend to form dead ends.
                sensitivity = (
                    0.75 * signal.get(cell, mean) + 0.25 * mean
                    if cell in occupied else mean * min(1, len(local) / 2)
                )
                priority[cell] = sensitivity + 0.5 * geometry[cell] + rng.uniform(0, 0.08)
            fraction = (0.03, 0.07, 0.05, 0.10)[(step - 1) % 4]
            additions = max(1, round(target * fraction))
            solid = occupied.copy()
            added = set()
            for _ in range(max(0, target - len(solid)) + additions):
                frontier = {other for cell in solid for other in neighbors[cell] if other not in solid}
                if not frontier:
                    break
                cell = max(frontier, key=lambda c: (priority[c], c))
                added.add(cell)
                solid.add(cell)
            if _trim(solid, pads | added, target, neighbors, priority) and solid != occupied:
                return {"mask": _encode(solid, shape), "params": {"added": len(added)}}

    priority = {cell: value + rng.uniform(0, 0.06 + 0.03 * (step % 4))
                for cell, value in geometry.items()}
    solid = _component(min(pads or domain), domain, neighbors)
    if not _trim(solid, pads, target, neighbors, priority):
        solid = _pad_paths(domain, pads, neighbors, priority)
        while len(solid) < target:
            frontier = {other for cell in solid for other in neighbors[cell] if other not in solid}
            if not frontier:
                break
            solid.add(max(frontier, key=lambda c: (priority[c], c)))
    if not pads <= solid or len(solid) > target:
        raise ValueError("Could not construct a connected pad layout within the target")
    return {"mask": _encode(solid, shape), "params": {"initial_layout": True}}
