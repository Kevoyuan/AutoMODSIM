from collections import deque
from itertools import product
from math import isfinite, sqrt

from automodsim.strategies import next_candidate


def _component(cells, start, neighbors):
    seen = {start}
    queue = deque([start])
    while queue:
        for neighbor in neighbors[queue.popleft()]:
            if neighbor in cells and neighbor not in seen:
                seen.add(neighbor)
                queue.append(neighbor)
    return seen


def _prune(solid, pads, neighbors, target, priority):
    """Remove the cheapest cells subject to a connectivity check."""
    solid = solid.copy()
    ranked = sorted(solid - pads, key=lambda cell: (priority(cell), cell))
    while len(solid) > target:
        previous_size = len(solid)
        for cell in ranked:
            if len(solid) <= target:
                break
            if cell not in solid:
                continue
            solid.remove(cell)
            if len(_component(solid, min(solid), neighbors)) != len(solid):
                solid.add(cell)
        if len(solid) == previous_size:
            break
    return solid


def _exchange(solid, pads, neighbors, opposite, energy, target):
    positive = sorted(value for value in energy.values() if value > 0)
    if not positive:
        return solid
    scale = positive[len(positive) // 2]

    def weight(cell):
        return min(12.0, energy[cell] / scale)

    def reinforcement(cell):
        # Opposing solid faces can transfer load through the new cell.
        return sum(
            sqrt(weight(left) * weight(right))
            for left, right in opposite[cell]
            if left in solid and right in solid
        )

    ranked = sorted(
        ((reinforcement(cell), cell) for cell in neighbors if cell not in solid),
        reverse=True,
    )
    added = set()
    limit = max(1, round(0.06 * target))
    for value, cell in ranked:
        if value <= 0 or len(added) == limit:
            break
        added.add(cell)
    if not added:
        return solid

    boundary = {
        cell for cell in solid
        if any(neighbor not in solid for neighbor in neighbors[cell])
    }
    anchors = {neighbor for cell in added for neighbor in neighbors[cell] if neighbor in solid}
    protected = pads | added | anchors | (solid - boundary)
    expanded = _prune(solid | added, protected, neighbors, target, weight)
    return expanded if len(expanded) <= target else solid


def propose_design(request):
    domain_mask = request["domain"]
    shape = tuple(request["problem"]["shape"])
    target = int(request["target"])

    def value_at(grid, cell):
        for index in cell:
            grid = grid[index]
        return grid

    def mask_grid(cells, prefix=()):
        if len(prefix) == len(shape):
            return int(prefix in cells)
        return [mask_grid(cells, prefix + (i,)) for i in range(shape[len(prefix)])]

    domain = {
        cell for cell in product(*(range(size) for size in shape))
        if value_at(domain_mask, cell)
    }
    pads = {
        cell for cell in product(*(range(size) for size in shape))
        if value_at(request["pads"], cell)
    }
    if not pads <= domain:
        raise ValueError("All pads must lie inside the design domain")
    neighbors = {}
    opposite = {}
    for cell in domain:
        pairs = [
            (cell[:axis] + (index - 1,) + cell[axis + 1:],
             cell[:axis] + (index + 1,) + cell[axis + 1:])
            for axis, index in enumerate(cell)
        ]
        neighbors[cell] = tuple(other for pair in pairs for other in pair if other in domain)
        opposite[cell] = tuple((left, right) for left, right in pairs if left in domain and right in domain)

    best = request.get("best")
    if request["step"] == 3 and best and best.get("energy") is not None:
        incumbent = {cell for cell in domain if value_at(best["mask"], cell)}
        try:
            energy = {cell: float(value_at(best["energy"], cell)) for cell in incumbent}
        except (IndexError, KeyError, TypeError, ValueError):
            energy = {}
        if energy and all(isfinite(value) and value >= 0 for value in energy.values()):
            changed = _exchange(incumbent, pads, neighbors, opposite, energy, target)
            if changed != incumbent:
                return {"mask": mask_grid(changed), "params": {"method": "opposing_face_exchange"}}

    candidate = next_candidate(request, "random")
    sampled = {
        cell for cell in product(*(range(size) for size in shape))
        if value_at(candidate["mask"], cell)
    }
    if (sampled and pads <= sampled <= domain and len(sampled) <= target
            and len(_component(sampled, min(sampled), neighbors)) == len(sampled)):
        return candidate

    # Start with the pad-bearing domain component. Keep sampled cells whenever
    # their removal can be avoided, and preserve material beside sampled paths.
    if not domain or target < 1:
        raise ValueError("A connected solid requires a nonempty domain and positive target")
    root = min(pads or (sampled & domain) or domain)
    connected = _component(domain, root, neighbors)
    if not pads <= connected:
        raise ValueError("The design domain does not connect all pads")

    def priority(cell):
        return cell in sampled, sum(neighbor in sampled for neighbor in neighbors[cell])

    repaired = _prune(connected, pads, neighbors, target, priority)
    if len(repaired) > target:
        raise ValueError("Connectivity-preserving repair could not reach the target")
    return {"mask": mask_grid(repaired), "params": {
        "method": "sample_guided_pruning",
        "sample_params": candidate.get("params"),
    }}
