"""Generate connected cantilever layouts and refine them using cell energies."""

import random

import numpy as np


def _reachable(start, cells, neighbors):
    seen = {start}
    pending = [start]
    while pending:
        for cell in neighbors[pending.pop()]:
            if cell in cells and cell not in seen:
                seen.add(cell)
                pending.append(cell)
    return seen


def _section_cost(section, moment, cell_depth_variance):
    count, first, second = section
    if not count:
        return 0.0
    inertia = second - first * first / count + count * cell_depth_variance
    return moment / inertia


def _section_exchange_costs(solid, shape):
    # Unit cell width and depth give a common scale for all span stations.
    depth = shape[1]
    variance = (2 / depth) ** 2 / 12
    sections = [[0, 0.0, 0.0] for _ in range(shape[0])]

    def update(cell, sign):
        y = (2 * cell[1] + 1) / depth - 1
        section = sections[cell[0]]
        section[0] += sign
        section[1] += sign * y
        section[2] += sign * y * y

    for cell in solid:
        update(cell, 1)
    moments = [(1 - (x + 0.5) / shape[0]) ** 2 for x in range(shape[0])]
    reference = sum(_section_cost(section, moment, variance)
                    for section, moment in zip(sections, moments)) / shape[0]

    def removal_cost(cell):
        x = cell[0]
        before = _section_cost(sections[x], moments[x], variance)
        update(cell, -1)
        after = _section_cost(sections[x], moments[x], variance)
        update(cell, 1)
        return (after - before) / reference if sections[x][0] > 1 else float("inf")

    return update, removal_cost


def _interface_exchange_costs(solid, neighbors, span):
    # Each occupied face across an axial cut contributes the same area.
    overlap = [0] * (span - 1)

    def interfaces(cell, occupied):
        x = cell[0]
        for other in neighbors[cell]:
            if other[0] != x and other in occupied:
                yield min(x, other[0])

    def update(cell, occupied, sign):
        for cut in interfaces(cell, occupied):
            overlap[cut] += sign

    for cell in solid:
        for cut in interfaces(cell, solid):
            if cut == cell[0]:
                overlap[cut] += 1
    active_costs = [1 / (1 + count) for count in overlap if count]
    reference = sum(active_costs) / max(1, len(active_costs)) if active_costs else 1.0

    def removal_cost(cell, occupied):
        # Marginal increase in 1 / (1 + overlap) for each affected cut.
        return sum(
            1 / (overlap[cut] * (1 + overlap[cut]))
            for cut in interfaces(cell, occupied)
        ) / reference

    return update, removal_cost


def propose_design(request):
    domain = np.asarray(request["domain"], dtype=bool)
    pads = np.asarray(request["pads"], dtype=bool)
    target = int(request["target"])
    step = int(request["step"])
    rng = random.Random(int(request["seed"]) * 1009 + step)
    coordinates = [tuple(map(int, cell)) for cell in np.argwhere(domain)]
    cells = set(coordinates)
    required = {tuple(map(int, cell)) for cell in np.argwhere(pads)}
    neighbors = {}
    for cell in coordinates:
        adjacent = []
        for axis in range(domain.ndim):
            for direction in (-1, 1):
                other = list(cell)
                other[axis] += direction
                other = tuple(other)
                if other in cells:
                    adjacent.append(other)
        neighbors[cell] = adjacent

    anchor = min(required or cells)
    solid = _reachable(anchor, cells, neighbors)
    if not required <= solid or target < max(1, len(required)):
        raise ValueError("No connected design can satisfy the pad and volume constraints")

    # The development cases span axis 0 and carry transverse loads on axis 1.
    # Retain bending material away from the neutral axis and a shear web.
    priority = {}
    for cell in coordinates:
        x = cell[0] / max(1, domain.shape[0] - 1)
        y = abs(2 * cell[1] / max(1, domain.shape[1] - 1) - 1)
        if domain.ndim == 3:
            z = abs(2 * cell[2] / max(1, domain.shape[2] - 1) - 1)
            web = (1 - z) ** 2
        else:
            # Keep material near alternating diagonals to link the flanges.
            signed_y = 2 * cell[1] / max(1, domain.shape[1] - 1) - 1
            diagonal = (1 - 2 * x) * (-1 if step % 2 else 1)
            web = max(0, 1 - abs(signed_y - diagonal))
        priority[cell] = (1.25 - 0.65 * x) * y ** 2 + 0.55 * web + rng.uniform(0, 0.035)

    best = request.get("best")
    mode = "connected_carve"
    if best is not None and best.get("energy") is not None:
        incumbent = np.asarray(best["mask"], dtype=bool)
        energy = np.asarray(best["energy"], dtype=float)
        if incumbent.shape == domain.shape and energy.size == domain.size:
            energy = energy.reshape(domain.shape)
            occupied = {cell for cell in coordinates if incumbent[cell]}
            if (required <= occupied and 0 < len(occupied) <= target
                    and len(_reachable(min(occupied), occupied, neighbors)) == len(occupied)):
                motion = {
                    cell: np.log1p(energy[cell])
                    for cell in occupied if np.isfinite(energy[cell]) and energy[cell] > 0
                }
                if motion:
                    scale = max(motion.values())
                    strength = {cell: value / scale for cell, value in motion.items()}
                    solid = occupied.copy()
                    # Rank vacant cells by adjacent incumbent energy and beam position.
                    # Restrict removals to low-priority cells whose deletion is safe.
                    additions = sorted(
                        (cell for cell in cells - occupied
                         if any(other in occupied for other in neighbors[cell])),
                        key=lambda cell: (
                            -(0.65 * max(strength.get(other, 0) for other in neighbors[cell])
                              + 0.35 * priority[cell]), cell),
                    )
                    removable = occupied - required
                    removal_score = {
                        cell: 0.8 * strength.get(cell, 0) + 0.2 * priority[cell]
                        for cell in removable
                    }
                    removals = sorted(removable, key=lambda cell: (removal_score[cell], cell))
                    section_aware = step >= 2
                    if section_aware:
                        update_section, removal_cost = _section_exchange_costs(solid, domain.shape)
                    interface_aware = step >= 4
                    if interface_aware:
                        update_interface, interface_cost = _interface_exchange_costs(
                            solid, neighbors, domain.shape[0]
                        )
                    count = 0
                    for added in additions:
                        if not any(other in solid for other in neighbors[added]):
                            continue
                        solid.add(added)
                        if section_aware:
                            update_section(added, 1)
                        if interface_aware:
                            update_interface(added, solid, 1)
                        if len(solid) > target:
                            candidates = removals
                            if section_aware:
                                candidates = sorted(
                                    removable & solid,
                                    key=lambda cell: (
                                        removal_score[cell] + 0.35 * removal_cost(cell)
                                        + (0.35 * interface_cost(cell, solid)
                                           if interface_aware else 0),
                                        cell,
                                    ),
                                )
                            for removed in candidates:
                                if removed not in solid:
                                    continue
                                trial = solid - {removed}
                                if len(_reachable(min(trial), trial, neighbors)) == len(trial):
                                    solid = trial
                                    if section_aware:
                                        update_section(removed, -1)
                                    if interface_aware:
                                        update_interface(removed, solid, -1)
                                    break
                            else:
                                solid.remove(added)
                                if section_aware:
                                    update_section(added, -1)
                                if interface_aware:
                                    update_interface(added, solid, -1)
                                continue
                        count += 1
                        if count >= max(1, round(target * (0.04 + 0.02 * (step % 3)))):
                            break
                    if count:
                        mode = "section_aware_exchange" if section_aware else "energy_exchange"
                        if interface_aware:
                            mode = "interface_aware_exchange"

    while len(solid) > target:
        for cell in sorted(solid - required, key=lambda cell: (priority[cell], cell)):
            trial = solid - {cell}
            if len(_reachable(min(trial), trial, neighbors)) == len(trial):
                solid = trial
                break
        else:
            raise ValueError("Could not carve a connected layout within the volume limit")

    mask = np.zeros(domain.shape, dtype=np.uint8)
    for cell in solid:
        mask[cell] = 1
    return {"mask": mask.tolist(), "params": {"method": mode}}
