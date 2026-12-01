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
        for cell in sorted(solid - pads, key=lambda c: (priority[c], c)):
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
        if (energy.size == domain.size and pads <= incumbent <= solid
                and incumbent and len(incumbent) <= target
                and len(_component(min(incumbent), incumbent, neighbors)) == len(incumbent)):
            energy = energy.reshape(domain.shape)
            values = [float(energy[c]) for c in sorted(incumbent)
                      if np.isfinite(energy[c]) and energy[c] > 0]
            scale = float(np.median(values)) if values else 1.0
            signal = {}
            for cell in incumbent:
                value = float(energy[cell])
                signal[cell] = (math.log1p(min(100.0, max(0.0, value / scale)))
                                if math.isfinite(value) else 0.0)

            # Apply the same bending term to additions and removals.
            # Estimate void-cell energy from adjacent solid in the same section
            # preferentially, so peaks do not spread as readily along the span.
            frontier = {c for c in solid - incumbent
                        if any(n in incumbent for n in neighbors[c])}
            priority = {}
            for cell in sorted(incumbent | frontier):
                adjacent = [n for n in neighbors[cell] if n in incumbent]
                if cell in incumbent:
                    local_energy = signal[cell]
                else:
                    weights = [2 if n[span] == cell[span] else 1 for n in adjacent]
                    local_energy = sum(w * signal[n] for w, n in zip(weights, adjacent)) / sum(weights)
                # Favor filling re-entrant gaps and carving from the surface.
                depth_offset = (2 * (cell[depth] - lo[depth])
                                / max(1, hi[depth] - lo[depth]) - 1)
                span_fraction = (cell[span] - lo[span]) / max(1, hi[span] - lo[span])
                section = (1.45 - 0.65 * span_fraction) * depth_offset**2
                priority[cell] = (local_energy + 1.35 * section
                                  + 0.18 * len(adjacent) + rng.uniform(0, 0.04))

            # Try small moves first, then widen the neighborhood on later steps.
            width = max(1, target * min(step, 4) // 75)
            additions = sorted(sorted(frontier), key=priority.__getitem__, reverse=True)[:width]
            trial = incumbent | set(additions)
            removal_priority = {c: priority[c] for c in incumbent}
            for cell in additions:
                removal_priority[cell] = math.inf
            carve(trial, target, removal_priority)
            if trial != incumbent and len(trial) <= target:
                solid = trial
                mode = "section_energy_exchange"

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
