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


def _carve_sections(solid, pads, target, neighbors, span, depth, lo, hi,
                    spacing, prior):
    """Greedily minimize the increase in a cantilever section surrogate."""
    dx, dy = spacing[span], spacing[depth]
    half_depth = (hi[depth] - lo[depth] + 1) * dy / 2
    center = (hi[depth] + lo[depth]) / 2
    # Use half-depth units and unit cell area. The intrinsic cell inertia
    # keeps the section formula finite for a single row of material.
    y = {c: (c[depth] - center) * dy / half_depth for c in solid}
    intrinsic = (dy / half_depth)**2 / 12
    shear = {c: 1 - y[c]**2 for c in solid}
    sections = {}
    for cell in sorted(solid):
        sections.setdefault(cell[span], []).append(cell)
    stats = {
        x: (len(row), sum(y[c] for c in row),
            sum(y[c]**2 + intrinsic for c in row), sum(shear[c] for c in row))
        for x, row in sections.items()
    }

    def removal(cell):
        x = cell[span]
        count, first, second, web = stats[x]
        if count <= 1:
            return math.inf, stats[x]
        after = (count - 1, first - y[cell],
                 second - y[cell]**2 - intrinsic, web - shear[cell])
        n, m, q, a = after
        inertia = second - first**2 / count
        remaining_inertia = q - m**2 / n
        arm = (hi[span] - x + 0.5) * dx / half_depth
        cost = arm**2 * (1 / remaining_inertia - 1 / inertia)
        cost += 3 * (1 / a - 1 / web)
        return cost, after

    while len(solid) > target:
        candidates = sorted(solid - pads,
                            key=lambda c: (removal(c)[0], prior[c], c))
        for cell in candidates:
            _, after = removal(cell)
            solid.remove(cell)
            if len(_component(min(pads or solid), solid, neighbors)) == len(solid):
                stats[cell[span]] = after
                break
            solid.add(cell)
        else:
            return False
    return True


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
    if best and step > 0 and step % 3 == 0:
        spacing = request.get("problem", {}).get("spacing", 1.0)
        spacing = np.broadcast_to(np.asarray(spacing, dtype=float), (domain.ndim,))
        trial = solid.copy()
        if _carve_sections(trial, pads, target, neighbors, span, depth, lo, hi,
                           spacing, prior):
            solid = trial
            mode = "section_stiffness_restart"
    if best and step % 3 != 0:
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
