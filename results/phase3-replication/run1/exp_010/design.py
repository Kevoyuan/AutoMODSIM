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


def _joint_exchange(incumbent, measured, mandatory, root, neighbors, target):
    active = incumbent.copy()
    protected = mandatory.copy()
    edited = set()
    for _ in range(2):
        frontier = {n for cell in incumbent & active for n in neighbors[cell]
                    if n not in incumbent and n not in active and n not in edited}
        additions = []
        for cell in frontier:
            contacts = set(neighbors[cell]) & active
            weights = sorted((measured.get(n, 0.0) for n in contacts), reverse=True)
            additions.append((sum(weights[:2]), cell, contacts))

        costs = {}
        for donor in (incumbent & active) - protected:
            # Penalize cutting material between two energetic occupied faces.
            span = 0.0
            for face in neighbors[donor]:
                opposite = tuple(2 * center - offset for center, offset in zip(donor, face))
                if face < opposite and face in active and opposite in active:
                    span += min(measured.get(face, 0.0), measured.get(opposite, 0.0))
            costs[donor] = measured[donor] + span

        pairs = []
        if len(active) < target:
            pairs = [(-gain, cell, None, contacts) for gain, cell, contacts in additions]
        else:
            for gain, cell, contacts in additions:
                pairs.extend((cost - gain, cell, donor, contacts)
                             for donor, cost in costs.items() if donor not in contacts)

        for _, cell, donor, contacts in sorted(pairs, key=lambda pair: pair[:3]):
            trial = active | {cell}
            if donor is not None:
                trial.remove(donor)
            if _component(trial, root, neighbors) == trial:
                active = trial
                protected.update(contacts)
                edited.update(n for contact in contacts for n in neighbors[contact])
                break
        else:
            break
    return active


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
    final_3d = incumbent is not None and domain.ndim == 3 and step >= 4
    if bridge_exchange or final_3d:
        active = incumbent.copy()
        operation = "gap reinforcement"
        energy = np.asarray(best.get("energy"), dtype=float)
        if energy.size != domain.size:
            energy = np.zeros(domain.shape)
        energy = energy.reshape(domain.shape)
        measured = {
            cell: float(energy[cell]) if np.isfinite(energy[cell]) and energy[cell] > 0 else 0.0
            for cell in incumbent
        }
    if final_3d:
        active = _joint_exchange(incumbent, measured, mandatory, root, neighbors, target)
        operation = "joint energy exchange"
    elif bridge_exchange:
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
                bridge += min(measured.get(tuple(lower), 0.0),
                              measured.get(tuple(upper), 0.0))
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
        for cell in sorted(frontier, key=gap_priority):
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
