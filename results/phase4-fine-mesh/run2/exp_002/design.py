from itertools import product
from math import isfinite


def propose_design(request):
    shape = tuple(request["problem"]["shape"])
    target = int(request["target"])
    step = int(request["step"])
    seed = int(request["seed"])
    coordinates = list(product(*(range(size) for size in shape)))

    def at(grid, cell):
        for index in cell:
            grid = grid[index]
        return grid

    domain = {cell for cell in coordinates if at(request["domain"], cell)}
    pads = {cell for cell in coordinates if at(request["pads"], cell)}
    neighbors = {}
    for cell in sorted(domain):
        adjacent = []
        for axis in range(len(shape)):
            for offset in (-1, 1):
                other = cell[:axis] + (cell[axis] + offset,) + cell[axis + 1:]
                if other in domain:
                    adjacent.append(other)
        neighbors[cell] = adjacent

    def component(solid, root):
        seen = {root}
        pending = [root]
        while pending:
            for other in neighbors[pending.pop()]:
                if other in solid and other not in seen:
                    seen.add(other)
                    pending.append(other)
        return seen

    if not domain or not pads <= domain or target < max(1, len(pads)):
        raise ValueError("Domain, pads and target cannot support a nonempty design")
    root = min(pads or domain)
    solid = component(domain, root)
    if not pads <= solid:
        raise ValueError("Mandatory pads occupy separate domain components")
    target = min(target, len(solid))

    # The development cases are cantilevers along axis 0 with transverse
    # loads along axis 1. Use unit cell area and omit common elastic factors.
    spacing = request["problem"].get("spacing", 1.0)
    if isinstance(spacing, (int, float)):
        spacing = (spacing,) * len(shape)
    axial_step, depth_step = spacing[:2]
    first = min(cell[0] for cell in solid)
    last = max(cell[0] for cell in solid)
    depth = {cell: (cell[1] + 0.5) * depth_step for cell in solid}
    moments = {x: ((last - x + 0.5) * axial_step) ** 2
               for x in range(first, last + 1)}

    # Vary the shear and longitudinal continuity penalty across proposals.
    shear = (4.0, 7.0, 2.0, 5.0, 3.0)[step % 5]
    continuity = 0.35 if len(shape) == 2 else 0.2
    sections = {x: set() for x in moments}

    best = request.get("best")
    incumbent = set()
    energy = {}
    if best:
        incumbent = {cell for cell in solid if at(best["mask"], cell)}
        field = best.get("energy")
        if field is not None:
            try:
                energy = {cell: float(at(field, cell)) for cell in incumbent}
            except (TypeError, ValueError, IndexError, KeyError):
                energy = {}
    positive = [value for value in energy.values() if isfinite(value) and value > 0]
    scale = sum(positive) / len(positive) if positive else 1.0

    def sensitivity(cell):
        value = energy.get(cell, 0)
        return min(4.0, max(0.0, value / scale)) if isfinite(value) else 0.0

    # Restart from the domain on step 1. Other feedback proposals regrow
    # a boundary band around the incumbent before reallocating its volume.
    added = set()
    if (step > 1 and incumbent and pads <= incumbent and root in incumbent
            and component(incumbent, root) == incumbent
            and len(incumbent) <= target):
        added = {cell for member in incumbent for cell in neighbors[member]
                 if cell not in incumbent}
        solid = incumbent | added
    for cell in solid:
        sections[cell[0]].add(cell)

    def cost(section, x):
        count = len(section)
        if not count:
            return 1e9
        center = sum(depth[cell] for cell in section) / count
        inertia = sum((depth[cell] - center) ** 2 for cell in section)
        inertia += count * depth_step ** 2 / 12
        return moments[x] / inertia + shear / count

    while len(solid) > target:
        current_cost = {x: cost(section, x) for x, section in sections.items()}

        def removal_key(cell):
            x = cell[0]
            section = sections[x]
            delta = cost(section - {cell}, x) - current_cost[x]
            links = sum(other in solid and other[0] != x for other in neighbors[cell])
            reference = current_cost[x] / len(section)
            delta += reference * (
                continuity * links + 0.25 * sensitivity(cell)
                - (0.25 + 0.12 * (step % 3)) * (cell in incumbent and bool(added))
            )
            # Deterministic seed-dependent tie breaking across a section.
            tie = sum((axis + 3) * value for axis, value in enumerate(cell))
            return delta, (tie * (seed + step + 1)) % 101, cell

        for cell in sorted(solid - pads - {root}, key=removal_key):
            remaining = solid - {cell}
            if len(component(remaining, root)) == len(remaining):
                solid = remaining
                sections[cell[0]].remove(cell)
                break
        else:
            raise ValueError("Could not prune the connected design to the target")

    def mask(prefix=()):
        axis = len(prefix)
        if axis == len(shape):
            return int(prefix in solid)
        return [mask(prefix + (index,)) for index in range(shape[axis])]

    return {"mask": mask(), "params": {"shear_weight": shear,
                                      "regrown_cells": len(added)}}
