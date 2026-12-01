from collections import deque
from itertools import product

import numpy as np


def _component(active, root, neighbors):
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
        if cell in protected or cell not in active:
            continue
        active.remove(cell)
        if len(_component(active, root, neighbors)) == len(active):
            removed += 1
        else:
            active.add(cell)
    return removed


def _occupied_distance(start, end, active, neighbors):
    pending = deque([(start, 0)])
    seen = {start}
    while pending:
        cell, distance = pending.popleft()
        if cell == end:
            return distance
        for other in neighbors[cell]:
            if other in active and other not in seen:
                seen.add(other)
                pending.append((other, distance + 1))
    raise ValueError("Incumbent must be face-connected")


def _local_removal_cost(cell, active, measured, neighbors):
    contacts = {other for other in neighbors[cell] if other in active}
    # Keep only the one-cell halo, with the donor itself excluded.
    halo = {
        other for other in product(*(range(index - 1, index + 2) for index in cell))
        if other != cell and other in active
    }
    component_peaks = []
    while contacts:
        connected = _component(halo, min(contacts), neighbors)
        reached = contacts & connected
        component_peaks.append(max(measured.get(other, 0.0) for other in reached))
        contacts.difference_update(reached)
    component_peaks.sort(reverse=True)
    penalty = component_peaks[1] if len(component_peaks) > 1 else 0.0
    return measured[cell] + penalty


def propose_design(request):
    domain = np.asarray(request["domain"], dtype=bool)
    pads = np.asarray(request["pads"], dtype=bool)
    cells = list(product(*(range(n) for n in domain.shape)))
    allowed = {cell for cell in cells if domain[cell]}
    mandatory = {cell for cell in cells if pads[cell]}
    root = min(mandatory or allowed)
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
    target = min(int(request["target"]), len(connected_domain))
    step = int(request["step"])
    best = request.get("best")
    incumbent = None
    if best is not None:
        mask = np.asarray(best["mask"], dtype=bool)
        incumbent = {cell for cell in cells if mask[cell]}

    bridge_exchange = False
    if incumbent is None or (domain.ndim == 3 and step == 2):
        from automodsim.strategies import next_candidate

        seed_mask = np.asarray(next_candidate(request, "random")["mask"], dtype=bool)
        preferred = {cell for cell in connected_domain if seed_mask[cell]} | mandatory
        active = preferred.copy()
        seed_connected = root in active and _component(active, root, neighbors) == active
        bridge_exchange = incumbent is not None and not seed_connected
        if not bridge_exchange and (len(active) != target or not seed_connected):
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
        operation = "connected seed"
    bypass_exchange = incumbent is not None and domain.ndim == 3 and step == 3
    if bridge_exchange or (incumbent is not None and domain.ndim == 3 and step >= 3):
        active = incumbent.copy()
        operation = "gap reinforcement" if bridge_exchange else "supported local exchange"
        if bypass_exchange:
            operation = "load-path bypass"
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

        def gap_priority(cell):
            # Two occupied faces on opposite sides let one addition connect
            # material across a gap. The weaker side limits the bridge score.
            bridge = 0.0
            for axis in range(domain.ndim):
                lower = list(cell)
                upper = list(cell)
                lower[axis] -= 1
                upper[axis] += 1
                lower, upper = tuple(lower), tuple(upper)
                strength = min(measured.get(lower, 0.0), measured.get(upper, 0.0))
                if bypass_exchange and strength > 0:
                    distance = _occupied_distance(lower, upper, incumbent, neighbors)
                    strength *= (distance - 2) / distance
                bridge += strength
            return -bridge, -support(cell), cell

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
        priority = gap_priority if bridge_exchange or bypass_exchange else (
            lambda cell: (-support(cell), cell)
        )
        local_donor_ranking = not bridge_exchange and not bypass_exchange
        if local_donor_ranking:
            operation = "local connectivity exchange"
        for cell in sorted(frontier, key=priority):
            if cell in edited_neighborhood:
                continue
            contacts = {n for n in neighbors[cell] if n in active}
            if not contacts:
                continue
            active.add(cell)
            donor_order = donors
            if local_donor_ranking and len(active) > target:
                # Rank against the proposed geometry, including the addition.
                # Stable sorting preserves the original donor ordering on ties.
                donor_order = sorted(
                    (donor for donor in donors if donor in active and donor not in protected | contacts),
                    key=lambda donor: _local_removal_cost(donor, active, measured, neighbors),
                )
            if len(active) > target and not _erode(
                active, donor_order, 1, protected | contacts, root, neighbors
            ):
                active.remove(cell)
                continue
            protected.update(contacts)
            edited_neighborhood.update(n for contact in contacts for n in neighbors[contact])
            exchanges += 1
            if exchanges == (1 if bypass_exchange else 2):
                break
    elif incumbent is not None and not (domain.ndim == 3 and step == 2):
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
