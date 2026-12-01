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


def _reinforcement_priority(cell, measured, energy, neighbors):
    adjacent = [other for other in neighbors[cell] if other in measured]
    # An occupied edge parallel to this offset supports a two-cell-wide path.
    support = 0.0
    for anchor in adjacent:
        offset = cell - anchor
        for continuation in neighbors[anchor]:
            parallel = continuation + offset
            if continuation in measured and parallel in neighbors[cell]:
                support = max(support, min(energy[anchor], energy[continuation]))
    return 0.5 * (max(energy[other] for other in adjacent) + support)


def _widen_edges(solid, occupied, pads, energy, geometry, target, count, priority, neighbors):
    added = set()
    while len(added) + 2 <= count:
        measured = solid & occupied
        frontier = {other for cell in measured for other in neighbors[cell]} - occupied - added
        pairs = {}
        for cell in frontier:
            for anchor in neighbors[cell]:
                if anchor not in measured:
                    continue
                offset = cell - anchor
                for other_anchor in neighbors[anchor]:
                    other = other_anchor + offset
                    if other <= cell or other not in frontier or other_anchor not in measured:
                        continue
                    if other not in neighbors[cell] or other_anchor not in neighbors[other]:
                        continue
                    pair = (cell, other)
                    support = min(energy[anchor], energy[other_anchor])
                    pairs[pair] = max(pairs.get(pair, 0), support)

        ranked = sorted(
            pairs,
            key=lambda pair: (-(pairs[pair] + 0.075 * sum(geometry[cell] for cell in pair)), pair),
        )
        for pair in ranked:
            widened = added | set(pair)
            trial = solid | widened
            _trim(trial, pads | widened, target, priority, neighbors)
            if len(trial) <= target:
                surviving = trial & occupied
                # Both new cells must still share a parallel incumbent edge.
                first, second = pair
                if any(
                    anchor + second - first in surviving
                    and anchor + second - first in neighbors[anchor]
                    and anchor + second - first in neighbors[second]
                    for anchor in neighbors[first] if anchor in surviving
                ):
                    solid = trial
                    added = widened
                    break
        else:
            break
    return solid, added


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
    paired_cells = 0
    refine = domain.ndim == 3 and step >= 4
    reinforce = domain.ndim == 3 and step == 2
    active_strides = [stride for stride, size in zip(strides, shape) if size > 1]
    if best is not None:
        occupied = set(np.flatnonzero(np.asarray(best["mask"], dtype=bool)))
        energy = _energies(best, shape, occupied)
        if energy is not None:
            solid = occupied.copy()
            added = set()
            count = max(1, round(target * (0.04 if step % 2 else 0.08)))
            priority = {cell: energy[cell] + 0.15 * geometry[cell] for cell in occupied}
            frontier = {other for cell in occupied for other in neighbors[cell]} - occupied
            if refine:
                count = max(1, round(target * 0.025))
            if reinforce:
                count = max(1, round(target * 0.04))
                solid, added = _widen_edges(
                    solid, occupied, pads, energy, geometry, target, count, priority, neighbors
                )
                frontier -= added
            paired_cells = len(added)
            while frontier and len(added) < count:
                frontier = {
                    cell for cell in frontier
                    if any(other in solid for other in neighbors[cell])
                }
                if not frontier:
                    break

                def addition_priority(cell):
                    if refine:
                        support = _bridge_priority(cell, solid & occupied, energy, active_strides, neighbors)
                    elif reinforce:
                        support = _reinforcement_priority(cell, measured, energy, neighbors)
                    else:
                        support = max(energy[other] for other in neighbors[cell] if other in occupied)
                    return support + 0.15 * geometry[cell]

                if refine or reinforce:
                    # Use measured energy only on surviving incumbent material.
                    measured = solid & occupied
                    frontier = {
                        cell for cell in frontier
                        if any(other in measured for other in neighbors[cell])
                    }
                    if not frontier:
                        break
                cell = max(frontier, key=lambda cell: (addition_priority(cell), -cell))
                frontier.remove(cell)
                solid.add(cell)
                _trim(solid, pads | added | {cell}, target, priority, neighbors)
                if len(solid) <= target:
                    added.add(cell)
                else:
                    solid.remove(cell)
            exchanges = len(added)
    if exchanges == 0:
        solid = _reachable(start, cells, neighbors)
        _trim(solid, pads, target, geometry, neighbors)

    if len(solid) > target:
        raise ValueError("Connected pruning could not reach the target")
    mask = np.zeros(domain.size, dtype=int)
    mask[list(solid)] = 1
    return {"mask": mask.reshape(shape).tolist(), "params": {"added_cells": exchanges, "paired_cells": paired_cells}}
