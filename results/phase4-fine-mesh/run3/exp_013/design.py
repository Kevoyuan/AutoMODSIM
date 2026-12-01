from itertools import combinations
import math
import random

import numpy as np


def _component(start, cells, neighbors):
    seen = {start}
    stack = [start]
    while stack:
        for other in neighbors[stack.pop()]:
            if other in cells and other not in seen:
                seen.add(other)
                stack.append(other)
    return seen


def _bridge_exchange(incumbent, neighbors, pads, target, span, signal, prior):
    """Fill axial gaps and fund them from lightly loaded surface material."""
    trial = incumbent.copy()
    protected = set(pads)
    bridges = []
    for cell in sorted(neighbors.keys() - incumbent):
        ends = tuple(n for n in neighbors[cell] if n[span] != cell[span])
        if len(ends) == 2 and all(n in incumbent for n in ends):
            # Both ends must carry load for a bridge to outrank a similar gap.
            benefit = min(signal(n) for n in ends) + 0.25 * prior[cell]
            bridges.append((benefit, cell, ends))

    moves = 0
    for _, cell, ends in sorted(bridges, reverse=True):
        if not all(n in trial for n in ends):
            continue
        trial.add(cell)
        if len(trial) > target:
            donors = sorted(
                trial - protected - {cell, *ends},
                key=lambda c: (
                    signal(c) + 0.55 * prior[c]
                    + 0.35 * sum(n in trial and n[span] != c[span] for n in neighbors[c]),
                    c,
                ),
            )
            for donor in donors:
                trial.remove(donor)
                if len(_component(cell, trial, neighbors)) == len(trial):
                    break
                trial.add(donor)
            else:
                trial.remove(cell)
                continue
        protected.update((cell, *ends))
        moves += 1
        if moves >= max(1, target // 32):
            break
    return trial


def _axial_pair_exchange(incumbent, neighbors, pads, target, span, signal, prior):
    """Extend an occupied axial fiber with two consecutive cells."""
    candidates = []
    for first in sorted(neighbors.keys() - incumbent):
        for second in neighbors[first]:
            if second in incumbent or second[span] <= first[span]:
                continue
            pair = {first, second}
            contacts = [
                (cell, other)
                for cell in pair
                for other in neighbors[cell]
                if other in incumbent
            ]
            axial_ends = [other for cell, other in contacts if cell[span] != other[span]]
            if not axial_ends or len({cell for cell, _ in contacts}) != 2:
                continue
            # Favor a continuous fiber with support at both new cells.
            benefit = sum(1 + signal(end) for end in axial_ends)
            benefit += 0.55 * (prior[first] + prior[second])
            candidates.append((benefit, first, second))

    for _, first, second in sorted(candidates, reverse=True):
        pair = {first, second}
        trial = incumbent | pair
        protected = pads | pair | (incumbent & (set(neighbors[first]) | set(neighbors[second])))
        while len(trial) > target:
            donors = sorted(
                trial - protected,
                key=lambda cell: (
                    signal(cell) + 0.55 * prior[cell]
                    + sum(other in trial and cell[span] != other[span] for other in neighbors[cell]),
                    cell,
                ),
            )
            for donor in donors:
                trial.remove(donor)
                if len(_component(first, trial, neighbors)) == len(trial):
                    break
                trial.add(donor)
            else:
                break
        if len(trial) <= target:
            return trial
    return incumbent


def _planar_exchange(incumbent, neighbors, pads, span, signal, prior):
    """Rank one-cell swaps while preserving the last face across each span cut."""
    def axial_contacts(cell, occupied):
        return {
            min(cell[span], other[span])
            for other in neighbors[cell]
            if other in occupied and other[span] != cell[span]
        }

    cut_counts = {}
    for cell in incumbent:
        for cut in axial_contacts(cell, incumbent):
            if cut == cell[span]:
                cut_counts[cut] = cut_counts.get(cut, 0) + 1

    donors = sorted(
        incumbent - pads, key=lambda c: (signal(c) + 0.55 * prior[c], c)
    )
    best_trial = incumbent
    best_gain = 0.0
    for addition in sorted(neighbors.keys() - incumbent):
        adjacent = [n for n in neighbors[addition] if n in incumbent]
        if not adjacent:
            continue
        for donor in donors:
            remaining = [n for n in adjacent if n != donor]
            if not remaining:
                continue
            gain = (
                sum(signal(n) for n in remaining) / len(remaining)
                + 0.55 * (prior[addition] - prior[donor]) - signal(donor)
            )
            if gain <= best_gain:
                continue
            trial = (incumbent - {donor}) | {addition}
            new_contacts = axial_contacts(addition, trial)
            if any(
                cut_counts[cut] == 1 and cut not in new_contacts
                for cut in axial_contacts(donor, incumbent)
            ):
                continue
            if len(_component(addition, trial, neighbors)) == len(trial):
                best_trial = trial
                best_gain = gain
    return best_trial


def _planar_pair_exchange(incumbent, neighbors, pads, span, signal, prior):
    """Move two cells together while protecting narrow span cuts."""
    def axial_faces(changed, occupied):
        return {
            (min(cell, other), max(cell, other))
            for cell in changed & occupied
            for other in neighbors[cell]
            if other in occupied and cell[span] != other[span]
        }

    def cut(face):
        return min(cell[span] for cell in face)

    counts = {}
    for face in axial_faces(incumbent, incumbent):
        index = cut(face)
        counts[index] = counts.get(index, 0) + 1

    donors = {
        cell: signal(cell) + 0.55 * prior[cell]
        for cell in sorted(incumbent - pads)
    }
    removals = sorted(
        combinations(donors, 2), key=lambda pair: sum(donors[c] for c in pair)
    )
    void = neighbors.keys() - incumbent
    best_trial = incumbent
    best_gain = 0.0
    for first in sorted(void):
        for second in neighbors[first]:
            if second not in void or second <= first:
                continue
            additions = {first, second}
            contacts = {
                c: incumbent.intersection(neighbors[c]) for c in additions
            }
            if not all(contacts.values()):
                continue
            # This upper bound allows early termination of the donor search.
            upper = sum(max(map(signal, contacts[c])) + 0.55 * prior[c] for c in additions)
            for pair in removals:
                cost = sum(donors[c] for c in pair)
                if upper - cost <= best_gain:
                    break
                removed = set(pair)
                supports = [contacts[c] - removed for c in sorted(additions)]
                if not all(supports):
                    continue
                gain = sum(
                    sum(map(signal, support)) / len(support)
                    for support in supports
                ) + 0.55 * (prior[first] + prior[second]) - cost
                if gain <= best_gain:
                    continue

                trial = (incumbent - removed) | additions
                changes = {}
                for faces, delta in (
                    (axial_faces(removed, incumbent), -1),
                    (axial_faces(additions, trial), 1),
                ):
                    for face in faces:
                        index = cut(face)
                        changes[index] = changes.get(index, 0) + delta
                if any(
                    counts.get(index, 0) + delta < min(2, counts.get(index, 0))
                    for index, delta in changes.items()
                ):
                    continue
                if len(_component(first, trial, neighbors)) == len(trial):
                    best_trial = trial
                    best_gain = gain
    return best_trial


def propose_design(request):
    domain = np.asarray(request["domain"], dtype=bool)
    pads = set(map(tuple, np.argwhere(request["pads"])))
    target = int(request["target"])
    step = int(request["step"])
    rng = random.Random(f'{request["seed"]}:{step}')
    cells = set(map(tuple, np.argwhere(domain)))
    neighbors = {}
    lo = [min(c[i] for c in cells) for i in range(domain.ndim)]
    hi = [max(c[i] for c in cells) for i in range(domain.ndim)]
    for cell in sorted(cells):
        adjacent = []
        for axis in range(domain.ndim):
            for delta in (-1, 1):
                other = list(cell)
                other[axis] += delta
                other = tuple(other)
                if other in cells:
                    adjacent.append(other)
        neighbors[cell] = adjacent

    # Development loads bend in the second coordinate direction.
    depth = 1
    span = max((i for i in range(domain.ndim) if i != depth),
               key=lambda i: hi[i] - lo[i])
    lateral = [i for i in range(domain.ndim) if i not in (span, depth)]
    phase = 0.0 if step == 0 else rng.uniform(-0.2, 0.2)
    prior = {}
    for c in sorted(cells):
        x = (c[span] - lo[span]) / max(1, hi[span] - lo[span])
        y = 2 * (c[depth] - lo[depth]) / max(1, hi[depth] - lo[depth]) - 1
        # Protect the bending flanges and a shear path between them.
        flange = (1.45 - 0.65 * x) * y**2
        if lateral:
            axis = lateral[0]
            z = (c[axis] - (lo[axis] + hi[axis]) / 2) / max(1, hi[axis] - lo[axis])
            web = 0.82 * math.exp(-((z - phase) / 0.26)**2)
        else:
            diagonal = 1 - 4 * abs((2 * x + phase) % 1 - 0.5)
            web = 0.82 * math.exp(-((y - diagonal) / 0.33)**2)
        prior[c] = flange + web + 0.10 * (1 - x) + rng.uniform(0, 0.035)

    root = min(pads or cells)
    solid = _component(root, cells, neighbors)
    if not pads <= solid or len(pads) > target or target < 1:
        raise ValueError("No connected mask can satisfy the pad constraints")

    def carve(solid, count, priority):
        for cell in sorted(solid - pads, key=priority.__getitem__):
            if len(solid) <= count:
                break
            solid.remove(cell)
            anchor = root if root in solid else min(solid)
            if len(_component(anchor, solid, neighbors)) != len(solid):
                solid.add(cell)

    best = request.get("best")
    mode = "section_carving"
    bridge_step = step % 3 == 0 and domain.ndim == 3
    planar_step = step == 3 and domain.ndim == 2
    if best and (step % 3 != 0 or bridge_step or planar_step):
        incumbent = set(map(tuple, np.argwhere(best["mask"])))
        energy = np.asarray(best.get("energy"), dtype=float)
        if energy.size == domain.size:
            energy = energy.reshape(domain.shape)
            values = [float(energy[c]) for c in incumbent if np.isfinite(energy[c]) and energy[c] > 0]
            scale = float(np.median(values)) if values else 1.0

            def signal(cell):
                value = float(energy[cell])
                return math.log1p(min(100.0, max(0.0, value / scale))) if math.isfinite(value) else 0.0

            if step == 4 and domain.ndim == 3:
                solid = _axial_pair_exchange(incumbent, neighbors, pads, target, span, signal, prior)
                mode = "axial_pair_exchange" if solid != incumbent else "incumbent"
            elif step == 4 and domain.ndim == 2:
                trial = _planar_pair_exchange(incumbent, neighbors, pads, span, signal, prior)
                if trial != incumbent:
                    solid = trial
                    mode = "planar_pair_exchange"
                else:
                    solid = incumbent
                    mode = "incumbent"
            elif planar_step:
                trial = _planar_exchange(incumbent, neighbors, pads, span, signal, prior)
                if trial != incumbent:
                    solid = trial
                    mode = "planar_energy_swap"
            elif bridge_step:
                trial = _bridge_exchange(incumbent, neighbors, pads, target, span, signal, prior)
                if trial != incumbent:
                    solid = trial
                    mode = "axial_bridge_exchange"
            else:
                frontier = {c for c in solid - incumbent if any(n in incumbent for n in neighbors[c])}
                priority = {c: 0.55 * prior[c] + signal(c) for c in incumbent}
                for c in frontier:
                    adjacent = [signal(n) for n in neighbors[c] if n in incumbent]
                    priority[c] = 0.55 * prior[c] + sum(adjacent) / len(adjacent)
                width = max(1, target // (16 if step % 2 else 9))
                additions = sorted(frontier, key=priority.__getitem__, reverse=True)[:width]
                if additions:
                    trial = incumbent | set(additions)
                    # Give new cells a chance to replace low-energy incumbent cells.
                    for cell in additions:
                        priority[cell] += 5.0
                    carve(trial, target, priority)
                    if len(trial) <= target and trial != incumbent:
                        solid = trial
                        mode = "energy_exchange"

    carve(solid, target, prior)
    if len(solid) > target:
        # Retry removals when earlier articulation cells become removable.
        while len(solid) > target:
            before = len(solid)
            carve(solid, target, prior)
            if len(solid) == before:
                raise ValueError("Could not construct a connected mask within the target")

    mask = np.zeros(domain.shape, dtype=int)
    for cell in solid:
        mask[cell] = 1
    return {"mask": mask.tolist(), "params": {"method": mode, "phase": phase}}
