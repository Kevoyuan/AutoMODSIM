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


def _trim(solid, pads, target, priority, neighbors):
    for cell in sorted(solid - pads, key=priority.__getitem__):
        if len(solid) <= target:
            return
        adjacent = [other for other in neighbors[cell] if other in solid]
        solid.remove(cell)
        if not adjacent or (
            len(adjacent) > 1
            and not set(adjacent) <= _reachable(adjacent[0], solid, neighbors)
        ):
            solid.add(cell)


def _energies(best, shape, occupied):
    energy = np.asarray(best.get("energy"), dtype=float)
    if energy.shape == shape:
        energy = energy.ravel()
    elif energy.shape == (int(np.prod(shape)),):
        pass
    elif energy.ndim == len(shape) + 1 and energy.shape[1:] == shape:
        energy = energy.mean(axis=0).ravel()
    elif energy.ndim == len(shape) + 1 and energy.shape[:-1] == shape:
        energy = energy.mean(axis=-1).ravel()
    else:
        return None
    energy = np.where(np.isfinite(energy), np.maximum(energy, 0), 0)
    scale = np.mean(energy[list(occupied)])
    return np.log1p(energy / scale) if scale > 0 else None


def _bridge_priority(cell, solid, energy, strides, neighbors):
    adjacent = set(neighbors[cell]) & solid
    local_energy = [energy[other] for other in adjacent]
    # Opposite occupied faces give the new cell a direct load-transfer path.
    bridge = max(
        (min(energy[cell - stride], energy[cell + stride])
         for stride in strides
         if cell - stride in adjacent and cell + stride in adjacent),
        default=0.0,
    )
    return 0.5 * max(local_energy) + 0.5 * np.mean(local_energy) + bridge


def _paired_refinement(solid, pads, target, count, energy, geometry, strides, neighbors):
    incumbent = solid.copy()
    added = set()
    frontier = {other for cell in solid for other in neighbors[cell]} - solid
    for _ in range(count):
        surviving = solid & incumbent
        removal_cost = {}
        for cell in surviving - pads:
            adjacent = surviving.intersection(neighbors[cell])
            # A quiet cell can still support an energized neighborhood.
            collateral = sum(energy[other] for other in adjacent) / max(1, len(neighbors[cell]))
            removal_cost[cell] = energy[cell] + 0.5 * collateral + 0.15 * geometry[cell]

        # Consider several donors for each receiver so that a cheap deletion
        # that destroys the receiver's supporting faces need not win.
        donors = sorted(removal_cost, key=lambda cell: (removal_cost[cell], cell))[:8]
        best_pair = None
        best_gain = -float("inf")
        for cell in sorted(frontier - added):
            supports = surviving.intersection(neighbors[cell])
            if not supports:
                continue
            for donor in (donors if len(solid) == target else [None]):
                if not supports - {donor}:
                    continue
                gain = _bridge_priority(cell, supports - {donor}, energy, strides, neighbors)
                gain += 0.15 * geometry[cell] - removal_cost.get(donor, 0)
                if gain <= best_gain:
                    continue
                trial = (solid | {cell}) - {donor}
                if donor is not None:
                    adjacent = trial.intersection(neighbors[donor])
                    if adjacent and not adjacent <= _reachable(min(adjacent), trial, neighbors):
                        continue
                best_pair = cell, donor
                best_gain = gain
        if best_pair is None:
            break
        cell, donor = best_pair
        solid.add(cell)
        solid.discard(donor)
        added.add(cell)
    return len(added)


def propose_design(request):
    domain = np.asarray(request["domain"], dtype=bool)
    shape = domain.shape
    cells = set(np.flatnonzero(domain))
    pads = set(np.flatnonzero(np.asarray(request["pads"], dtype=bool)))
    target = int(request["target"])
    step = int(request["step"])
    rng = random.Random(int(request["seed"]) * 104729 + step)
    coordinates = {cell: np.unravel_index(cell, shape) for cell in cells}
    strides = [int(np.prod(shape[axis + 1:])) for axis in range(domain.ndim)]
    neighbors = {}
    for cell, point in coordinates.items():
        neighbors[cell] = [
            cell + offset * stride
            for value, size, stride in zip(point, shape, strides)
            for offset in (-1, 1)
            if 0 <= value + offset < size and cell + offset * stride in cells
        ]

    start = min(pads or cells)
    solid = _reachable(start, cells, neighbors)
    if not pads <= solid or len(pads) > target:
        raise ValueError("Pads cannot fit in a connected design")

    # Favor material away from transverse neutral axes, especially at the root.
    span = int(np.argmax(shape))
    root = 0
    if pads:
        end_counts = [
            sum(coordinates[cell][span] == end for cell in pads)
            for end in (0, shape[span] - 1)
        ]
        root = shape[span] - 1 if end_counts[1] > end_counts[0] else 0
    geometry = {}
    for cell in sorted(solid):
        point = coordinates[cell]
        distance = abs(point[span] - root) / max(1, shape[span] - 1)
        radius = sum(
            (2 * point[axis] / (size - 1) - 1) ** 2
            for axis, size in enumerate(shape)
            if axis != span and size > 1
        )
        geometry[cell] = (1 - 0.85 * distance) * radius - 0.25 * distance
        geometry[cell] += rng.uniform(-0.02, 0.02)

    best = request.get("best")
    exchanges = 0
    refine = domain.ndim == 3 and step >= 4
    active_strides = [stride for stride, size in zip(strides, shape) if size > 1]
    if best is not None:
        occupied = set(np.flatnonzero(np.asarray(best["mask"], dtype=bool)))
        energy = _energies(best, shape, occupied)
        if energy is not None and refine:
            solid = occupied.copy()
            exchanges = _paired_refinement(
                solid, pads, target, max(1, round(target * 0.025)),
                energy, geometry, active_strides, neighbors,
            )
        elif energy is not None:
            solid = occupied.copy()
            added = set()
            count = max(1, round(target * (0.04 if step % 2 else 0.08)))
            priority = {cell: energy[cell] + 0.15 * geometry[cell] for cell in occupied}
            frontier = {other for cell in occupied for other in neighbors[cell]} - occupied
            while frontier and len(added) < count:
                frontier = {
                    cell for cell in frontier
                    if any(other in solid for other in neighbors[cell])
                }
                if not frontier:
                    break

                def addition_priority(cell):
                    support = max(energy[other] for other in neighbors[cell] if other in occupied)
                    return support + 0.15 * geometry[cell]

                cell = max(frontier, key=lambda cell: (addition_priority(cell), -cell))
                frontier.remove(cell)
                solid.add(cell)
                _trim(solid, pads | added | {cell}, target, priority, neighbors)
                if len(solid) <= target:
                    added.add(cell)
                else:
                    solid.remove(cell)
            exchanges = len(added)
    if exchanges == 0 and not (refine and best is not None and energy is not None):
        solid = _reachable(start, cells, neighbors)
        _trim(solid, pads, target, geometry, neighbors)

    if len(solid) > target:
        raise ValueError("Connected pruning could not reach the target")
    mask = np.zeros(domain.size, dtype=int)
    mask[list(solid)] = 1
    return {"mask": mask.reshape(shape).tolist(), "params": {"added_cells": exchanges}}
