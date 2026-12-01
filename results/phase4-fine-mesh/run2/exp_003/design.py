from collections import deque

import numpy as np

from automodsim.strategies import next_candidate


def _component(start, allowed, neighbors):
    reached = {start}
    queue = deque([start])
    while queue:
        for cell in neighbors[queue.popleft()]:
            if cell in allowed and cell not in reached:
                reached.add(cell)
                queue.append(cell)
    return reached


def _repair(solid, pads, domain, neighbors, target):
    """Keep the main body and reconnect missing pads by short face paths."""
    if not domain:
        return set()
    remaining = set(solid)
    components = []
    while remaining:
        part = _component(min(remaining), remaining, neighbors)
        components.append(part)
        remaining -= part
    body = max(components, key=lambda part: (len(part & pads), len(part)),
               default={min(pads or domain)})
    for pad in sorted(pads - body):
        if pad in body:
            continue
        predecessor = {pad: None}
        queue = deque([pad])
        while queue:
            cell = queue.popleft()
            if cell in body:
                while cell is not None:
                    body.add(cell)
                    cell = predecessor[cell]
                break
            for adjacent in neighbors[cell]:
                if adjacent not in predecessor:
                    predecessor[adjacent] = cell
                    queue.append(adjacent)
        if pad not in body:
            raise ValueError("Pads lie in disconnected domain components")
    while len(body) > target:
        fringe = (cell for cell in body - pads if
                  len(neighbors[cell]) < len(cell) * 2
                  or any(other not in body for other in neighbors[cell]))
        for cell in sorted(fringe, key=lambda c: (c in solid, c)):
            trial = body - {cell}
            if trial and _component(min(trial), trial, neighbors) == trial:
                body = trial
                break
        else:
            raise ValueError("Could not reconnect pads within target")
    while len(body) < target:
        frontier = {other for cell in body for other in neighbors[cell]} - body
        if not frontier:
            break
        cell = max(sorted(frontier), key=lambda c: (
            c in solid, sum(other in body for other in neighbors[c])))
        body.add(cell)
    return body


def _exchange(body, pads, neighbors, energy, target):
    """Move a small patch toward a seam with loaded neighbors."""
    frontier = {other for cell in body for other in neighbors[cell]} - body
    if not frontier:
        return body
    patch_size = max(2, min(8, target // 25))

    def support(cell):
        values = sorted((energy[other] for other in neighbors[cell]
                         if other in body), reverse=True)
        return sum(values[:2]) if len(values) >= 2 else 0.25 * sum(values)

    anchor = max(sorted(frontier), key=support)
    patch = {anchor}
    while len(patch) < patch_size:
        options = {other for cell in patch for other in neighbors[cell]}
        options &= frontier - patch
        if not options:
            break
        patch.add(max(sorted(options), key=support))
    trial = body | patch
    donors = body - pads
    while len(trial) > target:
        boundary = [cell for cell in donors
                    if sum(other in trial for other in neighbors[cell])
                    < 2 * len(cell)]
        for cell in sorted(boundary, key=lambda c: (
            energy[c] + 0.25 * sum(energy[n] for n in neighbors[c]),
            sum(n in trial for n in neighbors[c]), c)):
            reduced = trial - {cell}
            if _component(min(reduced), reduced, neighbors) == reduced:
                trial = reduced
                donors.remove(cell)
                break
        else:
            return body
    return trial


def propose_design(request):
    domain_mask = np.asarray(request["domain"], dtype=bool)
    pad_mask = np.asarray(request["pads"], dtype=bool)
    def occupied(mask):
        return set(map(tuple, np.argwhere(mask)))

    domain = occupied(domain_mask)
    pads = occupied(pad_mask)
    target = int(request["target"])
    if not pads <= domain or len(pads) > target:
        raise ValueError("Pads exceed the domain or target")
    if target == 0 or not domain:
        return {"mask": np.zeros(domain_mask.shape, dtype=int).tolist()}

    neighbors = {}
    for cell in domain:
        adjacent = []
        for axis in range(domain_mask.ndim):
            for delta in (-1, 1):
                other = cell[:axis] + (cell[axis] + delta,) + cell[axis + 1:]
                if other in domain:
                    adjacent.append(other)
        neighbors[cell] = adjacent

    best = request.get("best")
    body = None
    if request["step"] % 5 == 3 and best and best.get("energy") is not None:
        energy = np.asarray(best["energy"], dtype=float)
        if energy.size == domain_mask.size:
            energy = np.maximum(0, np.nan_to_num(
                energy.reshape(domain_mask.shape), nan=0, posinf=0, neginf=0))
            incumbent = occupied(np.asarray(best["mask"], dtype=bool))
            if incumbent and pads <= incumbent <= domain:
                trial = _exchange(incumbent, pads, neighbors, energy, target)
                if trial != incumbent:
                    body = trial
    params = {"method": "energy_patch"}
    if body is None:
        candidate = next_candidate(request, "random")
        solid = (occupied(np.asarray(candidate["mask"], dtype=bool)) & domain) | pads
        body = _repair(solid, pads, domain, neighbors, target)
        params = dict(candidate.get("params") or {})
        params["method"] = "connected_seed"
    mask = np.zeros(domain_mask.shape, dtype=int)
    for cell in body:
        mask[cell] = 1
    return {"mask": mask.tolist(), "params": params}
