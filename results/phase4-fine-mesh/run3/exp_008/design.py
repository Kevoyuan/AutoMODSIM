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


def _bending_exchange(incumbent, neighbors, pads, span, depth, signal):
    """Move material outward within a slice using its current centroid."""
    trial = incumbent.copy()
    edited = set()
    moves = 0
    for _ in range(max(1, len(incumbent) // 75)):
        sections = {}
        for cell in sorted(trial):
            sections.setdefault(cell[span], []).append(cell)
        candidates = []
        end = max(sections)
        length = end - min(sections) + 1
        for x, section in sections.items():
            count = len(section)
            center = sum(c[depth] for c in section) / count
            inertia = sum((c[depth] - center)**2 + 1 / 12 for c in section)
            moment_weight = ((end - x + 0.5) / length)**2
            for add in sorted({n for c in section for n in neighbors[c]
                               if n[span] == x and n not in trial and n not in edited}):
                contacts = {n for n in neighbors[add] if n in trial}
                if len(contacts) < 2:
                    continue
                for donor in section:
                    if donor in pads or donor in edited or donor in contacts:
                        continue
                    shift = add[depth] - donor[depth]
                    gain = ((add[depth] - center)**2 - (donor[depth] - center)**2
                            - shift**2 / count)
                    if gain <= 0:
                        continue
                    # Scale the reciprocal-inertia reduction and discount
                    # removal of material carrying high incumbent strain energy.
                    score = (moment_weight * gain / (inertia * (inertia + gain))
                             / (1 + signal(donor)))
                    candidates.append((score, add, donor))
        for _, add, donor in sorted(candidates, reverse=True):
            exchanged = (trial | {add}) - {donor}
            if len(_component(add, exchanged, neighbors)) == len(exchanged):
                trial = exchanged
                edited.update((add, donor))
                moves += 1
                break
        else:
            break
    return trial, moves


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
    bending_moves = 0
    bridge_step = step % 3 == 0 and domain.ndim == 3
    if best and (step % 3 != 0 or bridge_step):
        incumbent = set(map(tuple, np.argwhere(best["mask"])))
        energy = np.asarray(best.get("energy"), dtype=float)
        if energy.size == domain.size:
            energy = energy.reshape(domain.shape)
            values = [float(energy[c]) for c in incumbent if np.isfinite(energy[c]) and energy[c] > 0]
            scale = float(np.median(values)) if values else 1.0

            def signal(cell):
                value = float(energy[cell])
                return math.log1p(min(100.0, max(0.0, value / scale))) if math.isfinite(value) else 0.0

            if domain.ndim == 3 and step == 4:
                solid, bending_moves = _bending_exchange(
                    incumbent, neighbors, pads, span, depth, signal
                )
                mode = "centroidal_bending_exchange"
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
    params = {"method": mode, "phase": phase}
    if mode == "centroidal_bending_exchange":
        params["exchanges"] = bending_moves
    return {"mask": mask.tolist(), "params": params}
