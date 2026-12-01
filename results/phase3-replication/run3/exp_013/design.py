import numpy as np


def _component(start, cells, neighbors):
    seen = {start}
    pending = [start]
    while pending:
        for cell in neighbors[pending.pop()]:
            if cell in cells and cell not in seen:
                seen.add(cell)
                pending.append(cell)
    return seen


def _adaptive_exchange_count(count, step, best):
    """Reduce the batch when the controller measures weak improvement."""
    params = best.get("params")
    if not isinstance(params, dict):
        return count
    proposal_step = params.get("exchange_step")
    previous_score = params.get("exchange_base_score")
    score = best.get("score")
    if not isinstance(proposal_step, int) or not all(
        isinstance(value, (int, float)) and np.isfinite(value) and value > 0
        for value in (previous_score, score)
    ):
        return count
    if proposal_step == step - 1:
        gain = (previous_score - score) / previous_score
        fraction = float(np.clip(gain / 0.01, 0.5, 1.0))
    else:
        # A retained incumbent from an older slot indicates a rejected move.
        fraction = 0.5
    return max(1, round(count * fraction))


def _section_shear(counts, ligament, heights, pitch):
    """Estimate transverse shear flexibility from the first moment at row interfaces."""
    area = counts.sum(axis=-1, keepdims=True)
    offsets = heights - (counts * heights).sum(axis=-1, keepdims=True) / area
    inertia = (counts * (offsets**2 + pitch**2 / 12)).sum(axis=-1, keepdims=True)
    first_moment = np.cumsum(counts * offsets, axis=-1)[..., :-1]
    # A finite floor lets the proxy rank partially interrupted sections.
    flow = first_moment / inertia
    return (pitch**2 * flow**2 / np.maximum(ligament, 0.5)).sum(axis=-1)


def _prune_sections(solid, pads, start, neighbors, target, span, bend, coordinates, geometric):
    """Recompute the cost of removing a cell after each change to its section."""
    sections = {}
    for cell in sorted(solid):
        sections.setdefault(cell[span], set()).add(cell)
    reference_area = max(map(len, sections.values()))
    first_row = min(cell[bend] for cell in solid)
    last_row = max(cell[bend] for cell in solid)
    # Include empty domain rows so a gap still contributes to the estimate.
    row_count = last_row - first_row + 1
    pitch = 1.0 / max(1, row_count - 1)
    row_heights = pitch * np.arange(row_count)
    costs = {}

    def update(section):
        cells = sorted(sections[section])
        count = len(cells)
        if count <= 1:
            for cell in cells:
                costs[cell] = float("inf")
            return
        x = coordinates[cells[0]][0]
        heights = np.array([coordinates[cell][1] for cell in cells])
        offsets = heights - heights.mean()
        inertia = 12 * np.dot(offsets, offsets)
        # A small area term keeps the proxy finite for a one-row section.
        stiffness = inertia + 0.05 * count
        remaining = stiffness - 12 * count / (count - 1) * offsets**2 - 0.05
        remaining = np.maximum(remaining, 0.05 * (count - 1))
        bending = (1 - x)**2 * (1 / remaining - 1 / stiffness)
        row_ids = np.array([cell[bend] - first_row for cell in cells])
        counts = np.bincount(row_ids, minlength=row_count)
        # Count actual shared faces across each bending-row interface.
        overlap = np.zeros(row_count - 1, dtype=int)
        after_overlap = np.zeros((count, row_count - 1), dtype=int)
        section_cells = sections[section]
        for index, cell in enumerate(cells):
            row = row_ids[index]
            above = list(cell)
            above[bend] += 1
            if tuple(above) in section_cells:
                overlap[row] += 1
                after_overlap[index, row] -= 1
            below = list(cell)
            below[bend] -= 1
            if tuple(below) in section_cells:
                after_overlap[index, row - 1] -= 1
        after_overlap += overlap
        after = np.broadcast_to(counts, (count, row_count)).copy()
        after[np.arange(count), row_ids] -= 1
        shear_change = (
            _section_shear(after, after_overlap, row_heights, pitch)
            - _section_shear(counts, overlap, row_heights, pitch)
        )
        shear = 0.09 / (count * (count - 1)) + 0.075 * shear_change
        for cell, loss in zip(cells, bending + shear):
            costs[cell] = reference_area**2 * loss + 0.35 * geometric[cell]

    for section in sections:
        update(section)
    while len(solid) > target:
        for cell in sorted(solid - pads - {start}, key=lambda p: (costs[p], p)):
            solid.remove(cell)
            if len(_component(start, solid, neighbors)) == len(solid):
                sections[cell[span]].remove(cell)
                update(cell[span])
                break
            solid.add(cell)
        else:
            break


def propose_design(request):
    domain = np.asarray(request["domain"], dtype=bool)
    pads = {tuple(p) for p in np.argwhere(request["pads"])}
    cells = [tuple(p) for p in np.argwhere(domain)]
    allowed = set(cells)
    target = int(request["target"])
    if not pads <= allowed or len(pads) > target or not cells or target < 1:
        raise ValueError("Domain, pads and target cannot form a feasible solid")

    neighbors = {}
    for cell in cells:
        adjacent = []
        for axis in range(domain.ndim):
            for direction in (-1, 1):
                point = list(cell)
                point[axis] += direction
                point = tuple(point)
                if point in allowed:
                    adjacent.append(point)
        neighbors[cell] = adjacent

    spacing = np.broadcast_to(request["problem"].get("spacing", 1.0), (domain.ndim,))
    points = np.asarray(cells) * spacing
    extent = np.ptp(points, axis=0)
    span = int(np.argmax(extent))
    # The development loads act along axis 1. Use a transverse axis if needed.
    bend = 1 if domain.ndim > 1 and span != 1 else 0
    position = (points - points.min(axis=0)) / np.where(extent > 0, extent, 1)
    tip_pads = [p for p in sorted(pads) if p[span] == max(c[span] for c in cells)]
    tip_center = np.mean([p[bend] for p in tip_pads]) if tip_pads else None
    tip_height = 0.5
    if tip_center is not None and extent[bend] > 0:
        tip_height = (tip_center * spacing[bend] - points[:, bend].min()) / extent[bend]

    step = int(request["step"])
    rng = np.random.default_rng([int(request["seed"]), step])
    x = position[:, span]
    y = position[:, bend]
    # Two chords converge toward the loaded pad near the tip.
    convergence = x ** (2.0 + 0.35 * (step % 3))
    lower = convergence * tip_height
    upper = 1 - convergence * (1 - tip_height)
    chord = 1 - 2 * np.minimum(abs(y - lower), abs(y - upper))
    if domain.ndim == 3:
        width = next(axis for axis in range(3) if axis not in (span, bend))
        # A spanwise web transfers shear between the outer bending chords.
        # Center it between the chords and widen it near the loaded end,
        # where the converging chords deliver their load into the pad.
        width_position = position[:, width]
        width_center = 0.5
        if tip_pads and extent[width] > 0:
            pad_center = np.mean([p[width] for p in tip_pads]) * spacing[width]
            pad_center = (pad_center - points[:, width].min()) / extent[width]
            width_center += convergence * (pad_center - 0.5)
        web_half_width = 0.22 + 0.16 * convergence
        web = 0.86 - 0.6 * abs(width_position - width_center) / web_half_width
        chord = np.maximum(chord, web)
    priority = chord + 0.20 * (1 - x) + rng.uniform(0, 0.04, len(cells))
    geometric = dict(zip(cells, priority))

    start = min(pads or allowed)
    solid = _component(start, allowed, neighbors)
    if not pads <= solid:
        raise ValueError("Pads are in disconnected domain components")
    if not pads and len(solid) < min(target, len(cells)):
        remaining = allowed - solid
        while remaining:
            component = _component(min(remaining), remaining, neighbors)
            if len(component) > len(solid):
                solid = component
            remaining -= component
        start = min(solid)
    reachable = solid.copy()

    best = request.get("best")
    incumbent = set() if best is None else {tuple(p) for p in np.argwhere(best["mask"])}
    energy = np.asarray(None if best is None else best.get("energy"), dtype=float)
    exchanges = 0
    if (energy.shape == domain.shape and incumbent and pads <= incumbent <= reachable
            and len(incumbent) <= target):
        start = min(pads or incumbent)
        solid = _component(start, incumbent, neighbors)
        positive = [energy[p] for p in solid if np.isfinite(energy[p]) and energy[p] > 0]
        if solid == incumbent and positive:
            scale = np.quantile(positive, 0.90)
            sensitivity = {
                p: float(np.clip(energy[p] / scale, 0, 2)) if np.isfinite(energy[p]) else 0
                for p in solid
            }
            frontier = {q for p in solid for q in neighbors[p] if q not in solid}
            addition_score = {}
            for p in frontier:
                local = sorted((sensitivity[q] for q in neighbors[p] if q in solid), reverse=True)
                addition_score[p] = np.mean(local[:2]) + 0.35 * geometric[p]

            count = max(1, round(target * (0.025 + 0.015 * (step % 4))))
            if domain.ndim == 3:
                count = _adaptive_exchange_count(count, step, best)
            additions = sorted(frontier, key=lambda p: (-addition_score[p], p))[:count]
            solid.update(additions)
            removable = sorted(
                incumbent - pads - {start},
                key=lambda p: (sensitivity[p] + 0.35 * geometric[p], p),
            )
            for p in removable:
                if len(solid) <= target:
                    break
                solid.remove(p)
                if len(_component(start, solid, neighbors)) != len(solid):
                    solid.add(p)
            # If some exchanges cannot be made, undo the lowest-priority adds.
            for p in reversed(additions):
                if len(solid) <= target:
                    break
                solid.remove(p)
                if len(_component(start, solid, neighbors)) != len(solid):
                    solid.add(p)
            if len(solid) > target:
                solid = incumbent.copy()
            exchanges = len(solid - incumbent)

    if not exchanges:
        solid = reachable.copy()
        if domain.ndim == 3:
            coordinates = dict(zip(cells, zip(x, y)))
            _prune_sections(solid, pads, start, neighbors, target, span, bend, coordinates, geometric)
        else:
            for p in sorted(solid - pads - {start}, key=lambda p: (geometric[p], p)):
                if len(solid) <= target:
                    break
                solid.remove(p)
                if len(_component(start, solid, neighbors)) != len(solid):
                    solid.add(p)
        if len(solid) > target:
            # Greedy pruning can preserve a longer pad connection than the incumbent.
            if incumbent and pads <= incumbent <= reachable and len(incumbent) <= target:
                root = min(incumbent)
                if _component(root, incumbent, neighbors) == incumbent:
                    solid = incumbent
            if len(solid) > target:
                raise ValueError("Connected pad layout could not be built within target")

    mask = np.zeros(domain.shape, dtype=int)
    for p in solid:
        mask[p] = 1
    params = {"added_to_incumbent": exchanges}
    if domain.ndim == 3 and exchanges:
        score = best.get("score")
        if isinstance(score, (int, float)) and np.isfinite(score) and score > 0:
            params.update(exchange_step=step, exchange_base_score=float(score))
    return {"mask": mask.tolist(), "params": params}
