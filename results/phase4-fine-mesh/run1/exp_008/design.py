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


def _axial_face_exchange(solid, additions, removal_score, addition_score,
                         neighbors, shape, target):
    """Rank one exchange by the bending leverage of faces across axial cuts."""
    span, depth = shape
    variance = (2 / depth) ** 2 / 12
    heights = [(2 * y + 1) / depth - 1 for y in range(depth)]
    moments = [(1 - (x + 1) / span) ** 2 for x in range(span - 1)]
    sections = [[0, 0.0, 0.0] for _ in moments]
    for x, y in sorted(solid):
        if (x + 1, y) in solid:
            section = sections[x]
            section[0] += 1
            section[1] += heights[y]
            section[2] += heights[y] ** 2

    # Regularize thin or empty cuts with one cell's intrinsic inertia.
    def cost(cut, section):
        count, first, second = section
        inertia = second - first * first / max(1, count) + count * variance
        return moments[cut] / (inertia + variance)

    before = [cost(cut, section) for cut, section in enumerate(sections)]
    reference = sum(before) / max(1, len(before))
    if not reference:
        return solid

    def change_faces(trial, cell, sign, changed):
        x, y = cell
        height = heights[y]
        for other_x in (x - 1, x + 1):
            if (other_x, y) in trial:
                cut = min(x, other_x)
                section = changed.setdefault(cut, sections[cut].copy())
                section[0] += sign
                section[1] += sign * height
                section[2] += sign * height ** 2

    removals = removal_score if len(solid) == target else (None,)
    ranked = []
    for added in additions:
        trial = solid | {added}
        added_faces = {}
        change_faces(solid, added, 1, added_faces)
        for removed in removals:
            changed = {cut: section.copy() for cut, section in added_faces.items()}
            if removed is not None:
                change_faces(trial, removed, -1, changed)
            delta = sum(cost(cut, section) - before[cut]
                        for cut, section in changed.items())
            score = removal_score.get(removed, 0) - addition_score[added]
            ranked.append((score + 0.35 * delta / reference, added, removed))

    for _, added, removed in sorted(ranked):
        trial = solid | {added}
        if removed is not None:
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
                    addition_score = {
                        cell: 0.65 * max(strength.get(other, 0) for other in neighbors[cell])
                        + 0.35 * priority[cell]
                        for cell in cells - occupied
                        if any(other in occupied for other in neighbors[cell])
                    }
                    additions = sorted(addition_score, key=lambda cell: (-addition_score[cell], cell))
                    removable = occupied - required
                    removal_score = {
                        cell: 0.8 * strength.get(cell, 0) + 0.2 * priority[cell]
                        for cell in removable
                    }
                    if step >= 4 and domain.ndim == 2:
                        solid = _axial_face_exchange(
                            solid, additions, removal_score, addition_score,
                            neighbors, domain.shape, target,
                        )
                        mode = "axial_face_exchange"
                    else:
                        removals = sorted(removable, key=lambda cell: (removal_score[cell], cell))
                        section_aware = step >= 2
                        if section_aware:
                            update_section, removal_cost = _section_exchange_costs(solid, domain.shape)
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
                                            removal_score[cell] + 0.35 * removal_cost(cell), cell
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
