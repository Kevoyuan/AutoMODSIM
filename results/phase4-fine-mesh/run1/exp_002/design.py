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
                positive = [
                    energy[cell] for cell in occupied
                    if np.isfinite(energy[cell]) and energy[cell] > 0
                ]
                if positive:
                    # Clip isolated peaks and filter over the same face stencil
                    # on both sides of the solid boundary.
                    scale = float(np.percentile(positive, 90))
                    strength = {
                        cell: min(float(energy[cell]), scale) / scale
                        for cell in occupied
                        if np.isfinite(energy[cell]) and energy[cell] > 0
                    }
                    spacing = np.broadcast_to(
                        np.asarray(request["problem"].get("spacing", 1), dtype=float),
                        (domain.ndim,),
                    )
                    directional_weight = float(min(spacing)) / spacing
                    merit = {}
                    for cell in coordinates:
                        adjacent = neighbors[cell]
                        weights = [
                            directional_weight[next(
                                axis for axis, (a, b) in enumerate(zip(cell, other))
                                if a != b
                            )]
                            for other in adjacent
                        ]
                        filtered = (
                            strength.get(cell, 0)
                            + sum(weight * strength.get(other, 0)
                                  for weight, other in zip(weights, adjacent))
                        ) / (1 + sum(weights))
                        merit[cell] = filtered + 0.25 * priority[cell]

                    solid = occupied.copy()
                    additions = sorted(
                        (cell for cell in cells - occupied
                         if any(other in occupied for other in neighbors[cell])),
                        key=lambda cell: (-merit[cell], cell),
                    )
                    removals = sorted(
                        occupied - required, key=lambda cell: (merit[cell], cell),
                    )
                    # Alternate exchange sizes so a rejected large move can
                    # be followed by a smaller move from the same incumbent.
                    fraction = (0.02, 0.04, 0.015, 0.03)[(step - 1) % 4]
                    limit = max(1, round(target * fraction))
                    count = 0
                    for added in additions:
                        if not any(other in solid for other in neighbors[added]):
                            continue
                        solid.add(added)
                        if len(solid) > target:
                            for removed in removals:
                                if removed not in solid:
                                    continue
                                trial = solid - {removed}
                                if len(_reachable(min(trial), trial, neighbors)) == len(trial):
                                    solid = trial
                                    break
                            else:
                                solid.remove(added)
                                continue
                        count += 1
                        if count >= limit:
                            break
                    if count:
                        mode = "filtered_energy_exchange"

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
