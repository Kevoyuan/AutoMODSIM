import numpy as np


def _component(root, solid, neighbors):
    seen = {root}
    pending = [root]
    while pending:
        for cell in neighbors[pending.pop()]:
            if cell in solid and cell not in seen:
                seen.add(cell)
                pending.append(cell)
    return seen


def _prune(solid, pads, target, priority, neighbors):
    root = min(pads or solid)
    for cell in sorted(solid - pads, key=lambda cell: (priority[cell], cell)):
        if len(solid) <= target:
            break
        if cell == root:
            continue
        solid.remove(cell)
        if len(_component(root, solid, neighbors)) != len(solid):
            solid.add(cell)
    return solid


def _connect_pads(pads, neighbors, priority):
    """Join pad groups by shortest face paths, favoring useful material on ties."""
    root = min(pads)
    solid = {root}
    while pads - solid:
        parent = dict.fromkeys(sorted(solid))
        queue = list(parent)
        for cell in queue:
            if cell in pads - solid:
                while cell is not None:
                    solid.add(cell)
                    cell = parent[cell]
                break
            for other in sorted(neighbors[cell], key=lambda i: (-priority[i], i)):
                if other not in parent:
                    parent[other] = cell
                    queue.append(other)
        else:
            raise ValueError("Pads have no connecting path in the domain")
    return solid


def propose_design(request):
    domain = np.asarray(request["domain"], dtype=bool)
    shape = domain.shape
    cells = set(np.flatnonzero(domain))
    pads = set(np.flatnonzero(np.asarray(request["pads"], dtype=bool)))
    if not cells or pads - cells:
        raise ValueError("Expected a nonempty domain containing every pad")
    index = np.arange(domain.size).reshape(shape)
    neighbors = {cell: [] for cell in cells}
    for axis in range(domain.ndim):
        rows = np.moveaxis(index, axis, 0)
        for a, b in zip(rows[:-1].flat, rows[1:].flat):
            if a in cells and b in cells:
                neighbors[a].append(b)
                neighbors[b].append(a)

    step = int(request["step"])
    rng = np.random.default_rng([int(request["seed"]), step])
    coords = np.indices(shape).reshape(domain.ndim, -1)
    spacing = np.broadcast_to(request["problem"].get("spacing", 1), (domain.ndim,))
    span = int(np.argmax(np.asarray(shape) * spacing))
    # The development loads act along axis 1, so distance in that direction
    # supplies the lever arm for longitudinal bending.
    transverse = 1 if span != 1 else 0
    length = max(shape[span] - 1, 1)
    # End pads occur at both ends in the development cases. Favor the low
    # coordinate end where bending moment is expected to be largest.
    moment = 1.0 - 0.65 * coords[span] / length
    height = np.abs(2 * coords[transverse] / max(shape[transverse] - 1, 1) - 1)
    web = np.ones(domain.size)
    for axis in range(domain.ndim):
        if axis not in (span, transverse):
            web *= 1 - np.abs(2 * coords[axis] / max(shape[axis] - 1, 1) - 1)
    if domain.ndim == 2:
        # Keep some depth between the flanges for shear transfer.
        web = 1 - 0.5 * height
    priority = moment * height**2 + (0.32 if step == 2 else 0.20) * web
    priority += rng.uniform(0, 0.015, domain.size)
    target = int(request["target"])
    solid = _component(min(pads or cells), cells, neighbors)
    if pads - solid:
        raise ValueError("Pads have no connecting path in the domain")

    best = request.get("best")
    method = "section_pruning"
    if best and step != 2:
        original = set(np.flatnonzero(np.asarray(best["mask"], dtype=bool)))
        if (
            original and original <= solid and pads <= original
            and len(_component(min(original), original, neighbors)) == len(original)
        ):
            energy = np.asarray(best.get("energy"), dtype=float)
            if energy.size == domain.size:
                energy = np.nan_to_num(energy.reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
                positive = energy[energy > 0]
                if positive.size:
                    energy = np.log1p(9 * (np.maximum(energy, 0) / positive.max()))
                    energy /= energy.max()
                frontier = {other for cell in original for other in neighbors[cell]} - original
                count = max(1, round(len(original) * (0.025 + 0.02 * (step % 3))))
                ranked = sorted(
                    frontier,
                    key=lambda cell: priority[cell] + 0.65 * sum(
                        energy[other] for other in neighbors[cell] if other in original
                    ) / len(neighbors[cell]),
                    reverse=True,
                )
                added = set(ranked[:count])
                candidate = _prune(
                    original | added, pads | added, target, priority + energy, neighbors
                ) if added else original
                if candidate != original and len(candidate) <= target:
                    solid = candidate
                    method = "energy_exchange"

    if len(solid) > target:
        solid = _prune(solid, pads, target, priority, neighbors)
    if len(solid) > target:
        solid = _connect_pads(pads, neighbors, priority) if pads else {max(solid, key=priority.__getitem__)}
        if len(solid) > target:
            raise ValueError("Could not connect all pads within the cell budget")
        while len(solid) < target:
            frontier = {other for cell in solid for other in neighbors[cell]} - solid
            if not frontier:
                break
            solid.add(max(frontier, key=priority.__getitem__))

    mask = np.zeros(domain.size, dtype=int)
    mask[list(solid)] = 1
    return {"mask": mask.reshape(shape).tolist(), "params": {"method": method}}
