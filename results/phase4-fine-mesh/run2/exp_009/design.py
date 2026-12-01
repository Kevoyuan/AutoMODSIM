from collections import deque
from itertools import product
from math import isfinite, log1p, sqrt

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


def _supported_exchange(solid, pads, neighbors, energy, target):
    """Trade low-energy boundary cells for multiply supported voids."""
    positive = sorted(value for value in energy.values() if value > 0)
    if not positive:
        return solid
    scale = positive[len(positive) // 2]
    weights = {cell: log1p(min(value / scale, 12.0)) for cell, value in energy.items()}
    receivers = []
    for cell in neighbors.keys() - solid:
        supports = solid.intersection(neighbors[cell])
        if len(supports) >= 2:
            strongest = sorted((weights[other] for other in supports), reverse=True)[:2]
            gain = sqrt(strongest[0] * strongest[1])
            if gain > 0:
                receivers.append((gain, cell, supports))

    changed = solid.copy()
    protected = pads.copy()
    limit = max(1, round(0.025 * target))
    added = 0
    donors = {
        cell for cell in solid - pads
        if len(neighbors[cell]) < 2 * len(cell)
        or any(other not in solid for other in neighbors[cell])
    }
    for gain, cell, supports in sorted(receivers, reverse=True):
        if added == limit:
            break
        if not supports <= changed:
            continue
        expanded = changed | {cell}
        if len(expanded) > target:
            ranked = sorted(
                (weights[other], other)
                for other in (donors & changed) - protected - supports
                if weights[other] < gain
            )
            for _, donor in ranked:
                trial = expanded - {donor}
                if len(_component(trial, cell, neighbors)) == len(trial):
                    expanded = trial
                    break
            else:
                continue
        changed = expanded
        protected.update(supports)
        added += 1
    return changed


def _interface_exchange(solid, pads, neighbors, energy, target):
    """Rank feasible swaps by their net interface energy proxy."""
    positive = sorted(value for value in energy.values() if value > 0)
    if not positive:
        return solid
    scale = positive[len(positive) // 2]
    weights = {cell: log1p(min(value / scale, 12.0)) for cell, value in energy.items()}
    supports = {cell: solid.intersection(neighbors[cell]) for cell in neighbors}
    smoothed = {
        cell: 0.5 * (weights[cell] + sum(weights[other] for other in sorted(adjacent))
                     / len(adjacent)) if adjacent else weights[cell]
        for cell, adjacent in supports.items() if cell in solid
    }
    changed = solid.copy()
    protected = set()
    limit = max(1, round(0.02 * target))
    for _ in range(limit):
        receivers = []
        for cell in neighbors.keys() - solid - changed:
            anchors = supports[cell] & changed
            if len(anchors) >= 2:
                # A supported corner adds a local load path. Additional
                # faces strengthen that estimate, with diminishing returns.
                gain = sum(smoothed[other] for other in sorted(anchors)) / sqrt(len(anchors))
                receivers.append((gain, cell, anchors))

        donors = []
        for cell in (solid & changed) - pads - protected:
            adjacent = changed.intersection(neighbors[cell])
            if len(adjacent) < 2 * len(cell):
                # Prefer trimming protrusions. Charge extra for adjacent
                # removals so that successive swaps do not carve a notch.
                removed_faces = len(supports[cell] - changed)
                cost = max(weights[cell], smoothed[cell])
                cost *= (1 + len(adjacent) / (2 * len(cell))) * (1 + removed_faces)
                donors.append((cost, cell))
        donors.sort()

        best_margin = 0.0
        best_trial = None
        best_anchors = None
        for gain, cell, anchors in sorted(receivers, reverse=True):
            if gain <= best_margin:
                break
            expanded = changed | {cell}
            if len(expanded) <= target:
                best_margin, best_trial, best_anchors = gain, expanded, anchors
                break
            for cost, donor in donors:
                margin = gain - cost
                if margin <= best_margin:
                    break
                if donor in anchors:
                    continue
                trial = expanded - {donor}
                if len(_component(trial, cell, neighbors)) == len(trial):
                    best_margin, best_trial, best_anchors = margin, trial, anchors
                    break
        if best_trial is None:
            break
        changed = best_trial
        protected.update(best_anchors)
    return changed


def _corner_fill(solid, pads, neighbors, energy, target):
    """Fill a loaded concavity and trim a low-energy protrusion."""
    positive = sorted(value for value in energy.values() if value > 0)
    if not positive:
        return solid
    scale = positive[len(positive) // 2]
    weight = {cell: log1p(min(value / scale, 12.0)) for cell, value in energy.items()}

    receivers = []
    for cell in neighbors.keys() - solid:
        anchors = sorted(solid.intersection(neighbors[cell]))
        # Perpendicular faces identify an inside corner of the solid boundary.
        gain = max((
            sqrt(weight[left] * weight[right])
            for index, left in enumerate(anchors)
            for right in anchors[index + 1:]
            if sum(a != b for a, b in zip(left, right)) == 2
        ), default=0.0)
        if gain > 0:
            receivers.append((gain, cell, set(anchors)))

    donors = []
    for cell in solid - pads:
        adjacent = sorted(solid.intersection(neighbors[cell]))
        if len(adjacent) < 2 * len(cell):
            local = sum(weight[other] for other in adjacent) / max(1, len(adjacent))
            # Charge for both the donor's energy and the loaded faces it cuts.
            cost = weight[cell] + local * len(adjacent) / (2 * len(cell))
            donors.append((cost, cell))
    donors.sort()

    best_margin = 0.0
    best_trial = solid
    for gain, cell, anchors in sorted(receivers, reverse=True):
        if gain <= best_margin:
            break
        expanded = solid | {cell}
        if len(expanded) <= target:
            return expanded
        for cost, donor in donors:
            margin = gain - cost
            if margin <= best_margin:
                break
            if donor in anchors:
                continue
            trial = expanded - {donor}
            if len(_component(trial, cell, neighbors)) == len(trial):
                best_margin, best_trial = margin, trial
                break
    return best_trial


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

    usable_incumbent = False
    best = request.get("best")
    step = request["step"]
    refine_interface = step == 4 and len(shape) == 3
    refine_invalid_sample = step == 2
    if (step == 3 or refine_interface or refine_invalid_sample) and best and best.get("energy") is not None:
        incumbent = {cell for cell in domain if value_at(best["mask"], cell)}
        try:
            energy = {cell: float(value_at(best["energy"], cell)) for cell in incumbent}
        except (IndexError, KeyError, TypeError, ValueError):
            energy = {}
        usable_incumbent = bool(energy and all(isfinite(value) and value >= 0 for value in energy.values())
                and pads <= incumbent and len(incumbent) <= target
                and len(_component(incumbent, min(incumbent), neighbors)) == len(incumbent))
        if usable_incumbent:
            if refine_interface:
                changed = _interface_exchange(incumbent, pads, neighbors, energy, target)
                if changed != incumbent:
                    return {"mask": mask_grid(changed), "params": {"method": "net_interface_exchange"}}
            elif step == 3:
                changed = _exchange(incumbent, pads, neighbors, opposite, energy, target)
                if changed != incumbent:
                    return {"mask": mask_grid(changed), "params": {"method": "opposing_face_exchange"}}
                changed = _supported_exchange(incumbent, pads, neighbors, energy, target)
                if changed != incumbent:
                    return {"mask": mask_grid(changed), "params": {"method": "supported_exchange"}}

    candidate = next_candidate(request, "random")
    sampled = {
        cell for cell in product(*(range(size) for size in shape))
        if value_at(candidate["mask"], cell)
    }
    if (sampled and pads <= sampled <= domain and len(sampled) <= target
            and len(_component(sampled, min(sampled), neighbors)) == len(sampled)):
        return candidate

    if refine_invalid_sample and usable_incumbent:
        changed = _corner_fill(incumbent, pads, neighbors, energy, target)
        if changed != incumbent:
            return {"mask": mask_grid(changed), "params": {"method": "loaded_corner_fill"}}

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
