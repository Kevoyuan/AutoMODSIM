from itertools import product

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


def _reinforcement_scores(frontier, sensitivity, neighbors, spacing):
    # Include edge-sharing cells to capture the neighborhood of a stressed
    # chord or web, while requiring face contact with the incumbent.
    offsets = []
    for offset in product((-1, 0, 1), repeat=3):
        if 1 <= sum(abs(delta) for delta in offset) <= 2:
            distance = np.linalg.norm(np.asarray(offset) * spacing)
            offsets.append((offset, min(spacing) / distance))

    scores = {}
    for cell in frontier:
        weighted_energy = 0.0
        weight_sum = 0.0
        for offset, weight in offsets:
            nearby = tuple(c + delta for c, delta in zip(cell, offset))
            if nearby in sensitivity:
                weighted_energy += weight * sensitivity[nearby]
                weight_sum += weight
        face_contacts = sum(p in sensitivity for p in neighbors[cell])
        # Shrink estimates based on sparse evidence and favor reinforcement
        # that attaches along multiple faces.
        scores[cell] = weighted_energy / (1.0 + weight_sum) * (
            0.7 + 0.1 * min(face_contacts, 3)
        )
    return scores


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
            if domain.ndim == 3:
                reinforcement = _reinforcement_scores(
                    frontier, sensitivity, neighbors, spacing
                )
                addition_score = {
                    p: reinforcement[p] + 0.35 * geometric[p] for p in frontier
                }
            else:
                addition_score = {}
                for p in frontier:
                    local = sorted(
                        (sensitivity[q] for q in neighbors[p] if q in solid), reverse=True
                    )
                    addition_score[p] = np.mean(local[:2]) + 0.35 * geometric[p]

            count = max(1, round(target * (0.025 + 0.015 * (step % 4))))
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
    return {"mask": mask.tolist(), "params": {"added_to_incumbent": exchanges}}
