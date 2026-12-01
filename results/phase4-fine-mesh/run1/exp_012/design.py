"""Generate connected cantilever layouts and refine them using cell energies."""

from itertools import islice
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


def _axial_cut_costs(solid, neighbors, shape):
    """Estimate shear and bending flexibility across occupied axial cuts."""
    span, depth = shape[:2]
    # Rectangular-beam transverse shear peaks at mid-depth. Retain a
    # positive contribution at the flanges because the section is perforated.
    row_weights = [
        1.0 - 0.75 * ((2 * y + 1) / depth - 1) ** 2 for y in range(depth)
    ]
    variance = (2 / depth) ** 2 / 12
    rows = [(2 * y + 1) / depth - 1 for y in range(depth)]
    moments = [(1 - (x + 1) / span) ** 2 for x in range(span - 1)]
    face_area = [0.0] * (span - 1)
    overlap = [[0, 0.0, 0.0] for _ in range(span - 1)]

    def update_face(cut, row, sign):
        y = rows[row]
        face_area[cut] += sign * row_weights[row]
        section = overlap[cut]
        section[0] += sign
        section[1] += sign * y
        section[2] += sign * y * y

    for cell in sorted(solid):
        for other in neighbors[cell]:
            if other[0] > cell[0] and other in solid:
                update_face(cell[0], cell[1], 1)

    left = min(cell[0] for cell in solid)
    right = max(cell[0] for cell in solid)
    cuts = range(left, right)
    if not cuts:
        return lambda cell: 0.0, lambda cell: None, lambda cell: None

    def bending_cost(cut):
        if not overlap[cut][0]:
            return moments[cut] / (0.5 * variance)
        return _section_cost(overlap[cut], moments[cut], variance)

    shear_reference = sum(1 / face_area[x] for x in cuts) / len(cuts)
    bending_reference = sum(bending_cost(x) for x in cuts) / len(cuts)

    def removal_cost(cell):
        shear_change = 0.0
        bending_change = 0.0
        row = cell[1]
        for other in neighbors[cell]:
            if other[0] == cell[0] or other not in solid:
                continue
            cut = min(cell[0], other[0])
            if cut in cuts:
                area = face_area[cut]
                before = bending_cost(cut)
                update_face(cut, row, -1)
                shear_change += 1 / max(0.5 * row_weights[row], face_area[cut]) - 1 / area
                bending_change += bending_cost(cut) - before
                update_face(cut, row, 1)
        return shear_change / shear_reference + 0.5 * bending_change / bending_reference

    def add(cell):
        for other in neighbors[cell]:
            if other[0] != cell[0] and other in solid:
                update_face(min(cell[0], other[0]), cell[1], 1)

    def undo_add(cell):
        for other in neighbors[cell]:
            if other[0] != cell[0] and other in solid:
                update_face(min(cell[0], other[0]), cell[1], -1)

    return removal_cost, add, undo_add


def _paired_refinement(occupied, required, neighbors, strength, priority, shape):
    """Search two exchanges, retaining distinct connected first moves."""
    width = 8
    use_cut_cost = len(shape) == 3

    def moves(solid, forbidden):
        update, removal_cost = _section_exchange_costs(solid, shape)
        if use_cut_cost:
            cut_removal, add_faces, undo_faces = _axial_cut_costs(solid, neighbors, shape)
        candidates = []
        vacancies = {other for cell in solid for other in neighbors[cell]} - solid
        for added in sorted(vacancies - forbidden):
            adjacent = neighbors[added]
            hottest = max(strength.get(cell, 0) for cell in adjacent if cell in solid)
            # Reward a vacancy that links opposite occupied faces.
            bridge = max(
                (min(strength.get(a, 0), strength.get(b, 0))
                 for a in adjacent for b in adjacent
                 if a in solid and b in solid
                 and all(x + y == 2 * z for x, y, z in zip(a, b, added))),
                default=0,
            )
            reward = 0.65 * (hottest + bridge) + 0.35 * priority[added]
            update(added, 1)
            gain = removal_cost(added)
            removable = sorted(solid - required - forbidden)
            if use_cut_cost:
                add_faces(added)
                solid.add(added)
                cut_gain = cut_removal(added)
            for removed in removable:
                cost = 0.8 * strength.get(removed, 0) + 0.2 * priority[removed]
                score = cost - reward + 0.35 * (removal_cost(removed) - gain)
                if use_cut_cost:
                    score += 0.35 * (cut_removal(removed) - cut_gain)
                candidates.append((score, added, removed))
            if use_cut_cost:
                solid.remove(added)
                undo_faces(added)
            update(added, -1)

        for score, added, removed in sorted(candidates):
            trial = (solid | {added}) - {removed}
            if len(_reachable(min(trial), trial, neighbors)) == len(trial):
                yield score, added, removed, trial

    best_pair = None
    best_single = None
    first_moves = moves(occupied, set())
    if use_cut_cost:
        def distinct_additions(moves):
            seen = set()
            for move in moves:
                added = move[1]
                if added not in seen:
                    seen.add(added)
                    yield move

        first_moves = distinct_additions(first_moves)
    for first_score, added, removed, trial in islice(first_moves, width):
        if best_single is None:
            best_single = trial
        second = next(moves(trial, {added, removed}), None)
        if second is not None:
            second_score, _, _, final = second
            total = first_score + second_score
            if best_pair is None or total < best_pair[0]:
                best_pair = total, final
    return best_pair[1] if best_pair is not None else best_single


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
                    if step >= 4 and domain.ndim in (2, 3):
                        refined = _paired_refinement(
                            occupied, required, neighbors, strength, priority, domain.shape
                        )
                        if refined is not None:
                            mask = np.zeros(domain.shape, dtype=np.uint8)
                            for cell in refined:
                                mask[cell] = 1
                            return {"mask": mask.tolist(),
                                    "params": {"method": (
                                        "shear_and_bending_cut_two_exchange" if domain.ndim == 3
                                        else "two_exchange_lookahead"
                                    )}}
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
