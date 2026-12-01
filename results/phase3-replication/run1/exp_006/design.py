from heapq import heapify, heappop, heappush
from itertools import product

import numpy as np


def _component(active, root, neighbors):
    if root not in active:
        return set()
    seen = {root}
    pending = [root]
    while pending:
        for cell in neighbors[pending.pop()]:
            if cell in active and cell not in seen:
                seen.add(cell)
                pending.append(cell)
    return seen


def _erode(active, order, count, protected, root, neighbors):
    removed = 0
    for cell in order:
        if removed == count:
            break
        if cell == root or cell in protected or cell not in active:
            continue
        active.remove(cell)
        if len(_component(active, root, neighbors)) == len(active):
            removed += 1
        else:
            active.add(cell)
    return removed


def _join_seed(preferred, root, neighbors):
    """Join seed components by adding the fewest void cells per connection."""
    connected = _component(preferred, root, neighbors)
    while connected != preferred:
        pending = [(0, 0, cell) for cell in connected]
        heapify(pending)
        distance = {cell: (0, 0) for cell in connected}
        parent = {}
        while pending:
            added, length, cell = heappop(pending)
            if distance[cell] != (added, length):
                continue
            if cell in preferred and cell not in connected:
                while cell not in connected:
                    preferred.add(cell)
                    cell = parent[cell]
                connected = _component(preferred, root, neighbors)
                break
            for other in neighbors[cell]:
                cost = (added + (other not in preferred), length + 1)
                if other not in distance or cost < distance[other]:
                    distance[other] = cost
                    parent[other] = cell
                    heappush(pending, (*cost, other))
    return preferred


def propose_design(request):
    domain = np.asarray(request["domain"], dtype=bool)
    pads = np.asarray(request["pads"], dtype=bool)
    cells = list(product(*(range(n) for n in domain.shape)))
    allowed = {cell for cell in cells if domain[cell]}
    mandatory = {cell for cell in cells if pads[cell]}
    if not mandatory <= allowed:
        raise ValueError("Pads must be inside the design domain")
    root = min(mandatory or allowed, default=None)
    if root is None or (not mandatory and int(request["target"]) == 0):
        return {"mask": np.zeros(domain.shape, dtype=np.uint8).tolist()}
    neighbors = {}
    for cell in allowed:
        adjacent = []
        for axis in range(domain.ndim):
            for direction in (-1, 1):
                neighbor = list(cell)
                neighbor[axis] += direction
                neighbor = tuple(neighbor)
                if neighbor in allowed:
                    adjacent.append(neighbor)
        neighbors[cell] = adjacent
    connected_domain = _component(allowed, root, neighbors)
    if not mandatory <= connected_domain:
        raise ValueError("Pads do not share a connected design domain")
    target = min(int(request["target"]), len(connected_domain))
    step = int(request["step"])
    best = request.get("best")
    incumbent = None
    if best is not None:
        mask = np.asarray(best["mask"], dtype=bool)
        incumbent = {cell for cell in cells if mask[cell]}

    if incumbent is None or (domain.ndim == 3 and step == 2):
        from automodsim.strategies import next_candidate

        seed_mask = np.asarray(next_candidate(request, "random")["mask"], dtype=bool)
        preferred = {cell for cell in connected_domain if seed_mask[cell]} | mandatory
        operation = "connected seed"
        active = preferred.copy()
        if domain.ndim == 2 and preferred and _component(preferred, root, neighbors) != preferred:
            preferred.add(root)
            active = _join_seed(preferred.copy(), root, neighbors)
            if len(active) >= target:
                # Favor removing exposed original cells while retaining new bridges.
                order = sorted(active, key=lambda cell: (
                    cell not in preferred,
                    sum(other in active for other in neighbors[cell]),
                    cell,
                ))
                _erode(active, order, len(active) - target, mandatory, root, neighbors)
            preferred = active.copy()
            operation = "shortest-path seed repair"
        if len(active) != target or _component(active, root, neighbors) != active:
            # Erode from a connected superset. Retain the seed wherever possible.
            active = connected_domain.copy()
            order = sorted(active, key=lambda cell: (
                cell in preferred,
                sum(other in preferred for other in neighbors[cell]) if cell in preferred
                else -sum(other in preferred for other in neighbors[cell]),
                cell,
            ))
            removed = _erode(active, order, len(active) - target, mandatory, root, neighbors)
            if removed != len(connected_domain) - target and incumbent is not None:
                active = incumbent
    elif domain.ndim == 3 and step >= 4:
        active = incumbent.copy()
        operation = "supported local exchange"
        energy = np.asarray(best.get("energy"), dtype=float)
        if energy.size != domain.size:
            energy = np.zeros(domain.shape)
        energy = energy.reshape(domain.shape)
        measured = {
            cell: float(energy[cell]) if np.isfinite(energy[cell]) and energy[cell] > 0 else 0.0
            for cell in incumbent
        }
        frontier = {other for cell in incumbent for other in neighbors[cell]
                    if other not in incumbent}

        def support(cell):
            contacts = sorted((measured[n] for n in neighbors[cell] if n in incumbent),
                              reverse=True)
            return contacts[0] + (contacts[1] if len(contacts) > 1 else 0.0)

        donors = sorted(incumbent - mandatory, key=lambda cell: (
            measured[cell],
            sum(measured.get(n, 0.0) for n in neighbors[cell]),
            cell,
        ))
        # Freeze the original contacts of each successful addition so that
        # subsequent donations cannot undo its support.
        protected = mandatory.copy()
        edited_neighborhood = set()
        exchanges = 0
        for cell in sorted(frontier, key=lambda cell: (-support(cell), cell)):
            if cell in edited_neighborhood:
                continue
            contacts = {n for n in neighbors[cell] if n in active}
            if not contacts:
                continue
            active.add(cell)
            if len(active) > target and not _erode(
                active, donors, 1, protected | contacts, root, neighbors
            ):
                active.remove(cell)
                continue
            protected.update(contacts)
            edited_neighborhood.update(n for contact in contacts for n in neighbors[contact])
            exchanges += 1
            if exchanges == 2:
                break
    else:
        active = incumbent.copy()
        energy = np.asarray(best.get("energy"), dtype=float)
        if energy.size == domain.size:
            energy = energy.reshape(domain.shape)
        else:
            energy = np.zeros(domain.shape)
        measured = {cell: max(0.0, float(energy[cell])) for cell in incumbent}
        scale = np.mean(list(measured.values())) or 1.0
        measured = {cell: np.log1p(value / scale) for cell, value in measured.items()}
        rng = np.random.default_rng([int(request["seed"]), step])
        jitter = {cell: rng.uniform(0, 0.025) for cell in sorted(connected_domain)}
        frontier = {other for cell in incumbent for other in neighbors[cell]
                    if other not in incumbent}

        def addition_priority(cell):
            contact = [measured[n] for n in neighbors[cell] if n in incumbent]
            return max(contact) + 0.35 * sum(contact) / domain.ndim + jitter[cell]

        def removal_priority(cell):
            contact = [measured[n] for n in neighbors[cell] if n in incumbent]
            return measured[cell] + 0.3 * sum(contact) / max(1, len(contact)) + jitter[cell]

        budget = max(1, round(target * (0.10 if step <= 1 else 0.05)))
        additions = sorted(frontier, key=addition_priority, reverse=True)[:budget]
        donors = sorted(incumbent - mandatory, key=removal_priority)
        # Each addition must survive its paired deletion. Failed exchanges roll back.
        for cell in additions:
            active.add(cell)
            if len(active) > target:
                removed = _erode(active, donors, 1, mandatory, root, neighbors)
                if not removed:
                    active.remove(cell)
        operation = "energy exchange"

    if len(active) > target or not mandatory <= active or _component(active, root, neighbors) != active:
        raise ValueError("Could not construct a connected pad-preserving mask within target")
    mask = np.zeros(domain.shape, dtype=np.uint8)
    for cell in active:
        mask[cell] = 1
    return {"mask": mask.tolist(), "params": {"operation": operation}}
