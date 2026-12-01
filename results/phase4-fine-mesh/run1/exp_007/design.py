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

    def change_cost(cell, sign):
        x = cell[0]
        if sign < 0 and sections[x][0] <= 1:
            return float("inf")
        before = _section_cost(sections[x], moments[x], variance)
        update(cell, sign)
        after = _section_cost(sections[x], moments[x], variance)
        update(cell, -sign)
        return (after - before) / reference

    return update, change_cost


def _local_exchange(solid, additions, removal_score, addition_score, neighbors, shape, target):
    """Rank short material relocations by their energy and net bending cost."""
    update_section, change_cost = _section_exchange_costs(solid, shape)
    candidates = []
    for added in additions:
        gain = addition_score(added)
        if len(solid) < target:
            candidates.append((-gain + 0.35 * change_cost(added, 1), added, added))
            continue
        nearby = set(neighbors[added])
        for neighbor in neighbors[added]:
            nearby.update(neighbors[neighbor])
        addition_cost = change_cost(added, 1)
        update_section(added, 1)
        for removed in nearby & removal_score.keys():
            score = removal_score[removed] - gain
            score += 0.35 * (addition_cost + change_cost(removed, -1))
            candidates.append((score, added, removed))
        update_section(added, -1)

    for _, added, removed in sorted(candidates):
        trial = solid | {added}
        if added != removed:
            trial.remove(removed)
        if len(_reachable(min(trial), trial, neighbors)) == len(trial):
            return trial
    return solid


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

    if not cells or not required <= cells:
        raise ValueError("The domain must be nonempty and contain every pad")
    anchor = min(required or cells)
    solid = _reachable(anchor, cells, neighbors)
    if not required <= solid or target < max(1, len(required)):
        raise ValueError("No connected design can satisfy the pad and volume constraints")

    # The development cases span axis 0 and carry transverse loads on axis 1.
    # Retain bending material away from the neutral axis and a shear web.
    priority = {}
    for cell in coordinates:
        x = cell[0] / max(1, domain.shape[0] - 1)
        signed_y = 2 * cell[1] / max(1, domain.shape[1] - 1) - 1
        y = abs(signed_y)
        if domain.ndim == 3:
            z = abs(2 * cell[2] / max(1, domain.shape[2] - 1) - 1)
            web = (1 - z) ** 2
        else:
            # Keep material near alternating diagonals to link the flanges.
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
                    def addition_score(cell):
                        return (0.65 * max(strength.get(other, 0) for other in neighbors[cell])
                                + 0.35 * priority[cell])

                    additions = sorted(
                        (cell for cell in cells - occupied
                         if any(other in occupied for other in neighbors[cell])),
                        key=lambda cell: (-addition_score(cell), cell),
                    )
                    removable = occupied - required
                    removal_score = {
                        cell: 0.8 * strength.get(cell, 0) + 0.2 * priority[cell]
                        for cell in removable
                    }
                    if step >= 4:
                        solid = _local_exchange(solid, additions, removal_score, addition_score,
                                                neighbors, domain.shape, target)
                        if solid != occupied:
                            mode = "local_section_exchange"
                    else:
                        removals = sorted(removable, key=lambda cell: (removal_score[cell], cell))
                        section_aware = step >= 2
                        if section_aware:
                            update_section, change_cost = _section_exchange_costs(solid, domain.shape)
                        count = 0
                        for added in additions:
                            if not any(other in solid for other in neighbors[added]):
                                continue
                            solid.add(added)
                            if section_aware:
                                update_section(added, 1)
                            if len(solid) > target:
                                candidates = removals
                                if section_aware:
                                    candidates = sorted(
                                        removable & solid,
                                        key=lambda cell: (
                                            removal_score[cell] + 0.35 * change_cost(cell, -1), cell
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
                                        break
                                else:
                                    solid.remove(added)
                                    if section_aware:
                                        update_section(added, -1)
                                    continue
                            count += 1
                            if count >= max(1, round(target * (0.04 + 0.02 * (step % 3)))):
                                break
                        if count:
                            mode = "section_aware_exchange" if section_aware else "energy_exchange"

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
