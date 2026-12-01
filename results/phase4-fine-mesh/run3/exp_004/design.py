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
    if best:
        incumbent = set(map(tuple, np.argwhere(best["mask"])))
        energy = np.asarray(best.get("energy"), dtype=float)
        if energy.size == domain.size:
            energy = energy.reshape(domain.shape)
            values = [float(energy[c]) for c in incumbent if np.isfinite(energy[c]) and energy[c] > 0]
            scale = float(np.median(values)) if values else 1.0

            def signal(cell):
                value = float(energy[cell])
                return math.log1p(min(100.0, max(0.0, value / scale))) if math.isfinite(value) else 0.0

            frontier = {c for c in solid - incumbent if any(n in incumbent for n in neighbors[c])}
            priority = {c: 0.55 * prior[c] + signal(c) for c in incumbent}
            for c in frontier:
                adjacent = [signal(n) for n in neighbors[c] if n in incumbent]
                priority[c] = 0.55 * prior[c] + sum(adjacent) / len(adjacent)
            if step % 3 == 0:
                # Swap within a slice to preserve the incumbent volume profile.
                # Favor continuous spanwise paths through neighboring slices.
                trial = incumbent.copy()
                swaps = []
                for added in frontier:
                    for removed in neighbors[added]:
                        if removed not in incumbent or removed in pads or removed[span] != added[span]:
                            continue
                        delta = priority[added] - priority[removed]
                        for cell, sign in ((added, 1), (removed, -1)):
                            axial_contacts = sum(
                                n in incumbent and n[span] != cell[span]
                                for n in neighbors[cell]
                            )
                            delta += sign * 0.45 * axial_contacts
                        if delta > 0:
                            swaps.append((delta, added, removed))

                edited = set()
                for _, added, removed in sorted(swaps, reverse=True):
                    # Keep accepted moves outside each other's face neighborhoods.
                    if {added, removed} & edited:
                        continue
                    candidate = (trial | {added}) - {removed}
                    anchor = root if root in candidate else min(candidate)
                    if len(_component(anchor, candidate, neighbors)) != len(candidate):
                        continue
                    trial = candidate
                    edited.update((added, removed))
                    edited.update(neighbors[added])
                    edited.update(neighbors[removed])
                    if len(trial - incumbent) >= max(1, target // 16):
                        break
                if trial != incumbent:
                    solid = trial
                    mode = "section_preserving_exchange"
                frontier = set()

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
