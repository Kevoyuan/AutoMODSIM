import itertools
import math
import random


def _at(array, cell):
    for index in cell:
        array = array[index]
    return array


def _component(solid, neighbors, start):
    seen = {start}
    pending = [start]
    while pending:
        for cell in neighbors[pending.pop()]:
            if cell in solid and cell not in seen:
                seen.add(cell)
                pending.append(cell)
    return seen


def propose_design(request):
    """Allocate material by section stiffness and refine with measured energy."""
    domain = request["domain"]
    problem = request["problem"]
    shape = tuple(problem["shape"])
    axis = max(range(len(shape)), key=shape.__getitem__)
    # Development reactions are along the second coordinate.
    bending = 1 if axis != 1 else 0
    cells = {
        cell for cell in itertools.product(*(range(n) for n in shape))
        if _at(domain, cell)
    }
    pads = {cell for cell in cells if _at(request["pads"], cell)}
    neighbors = {}
    for cell in sorted(cells):
        adjacent = []
        for dim in range(len(shape)):
            for offset in (-1, 1):
                other = cell[:dim] + (cell[dim] + offset,) + cell[dim + 1:]
                if other in cells:
                    adjacent.append(other)
        neighbors[cell] = tuple(adjacent)

    if pads:
        solid = _component(cells, neighbors, min(pads))
    else:
        solid = set()
        remaining = set(cells)
        while remaining:
            component = _component(remaining, neighbors, min(remaining))
            if len(component) > len(solid):
                solid = component
            remaining.difference_update(component)
    target = min(int(request["target"]), len(solid))
    if not pads <= solid or target < max(1, len(pads)):
        raise ValueError("No connected nonempty design fits the pads and target")

    step = int(request["step"])
    rng = random.Random(int(request["seed"]) + 104729 * step)
    tie = {cell: rng.random() for cell in sorted(solid)}
    sections = [set() for _ in range(shape[axis])]
    for cell in solid:
        sections[cell[axis]].add(cell)
    depth = max(1, shape[bending])
    height = {cell: (cell[bending] + 0.5) / depth - 0.5 for cell in solid}
    root, tip = min(c[axis] for c in solid), max(c[axis] for c in solid)
    if pads:
        end_counts = [sum(c[axis] == end for c in pads) for end in (root, tip)]
        if end_counts[1] > end_counts[0]:
            root, tip = tip, root
    # A second construction tests a stronger shear and continuity weight.
    shear = 0.05 if step != 2 else 0.12
    continuity = 0.025 if step != 2 else 0.06
    moment = [
        (0.12 + abs(tip - x) / max(1, abs(tip - root))) ** 2
        for x in range(shape[axis])
    ]

    def section_cost(count, first, second, x):
        area = max(count, 0.25)
        inertia = second - first * first / area + count / (12 * depth ** 2)
        return moment[x] / max(inertia, 0.001) + shear * 12 / area

    def section_stats():
        return [
            (len(section), math.fsum(height[c] for c in section),
             math.fsum(height[c] ** 2 for c in section))
            for section in sections
        ]

    def marginal(cell, direction, stats):
        x = cell[axis]
        count, first, second = stats[x]
        z = height[cell]
        change = section_cost(count + direction, first + direction * z,
                              second + direction * z * z, x)
        axial = sum(n in solid and n[axis] != x for n in neighbors[cell])
        return (section_cost(count, first, second, x) - change) * direction + (
            continuity * axial * (1 + moment[x])
        )

    def add(cell):
        solid.add(cell)
        sections[cell[axis]].add(cell)

    def remove(cell):
        solid.remove(cell)
        sections[cell[axis]].remove(cell)

    def try_remove(cell):
        remove(cell)
        if solid and len(_component(solid, neighbors, min(solid))) == len(solid):
            return True
        add(cell)
        return False

    best = request.get("best")
    energy = {}
    mode = "section_erosion"
    if best and step != 2:
        incumbent = {cell for cell in solid if _at(best["mask"], cell)}
        if (incumbent and pads <= incumbent and len(incumbent) <= target
                and len(_component(incumbent, neighbors, min(incumbent))) == len(incumbent)):
            for cell in sorted(solid - incumbent):
                remove(cell)
            mode = "energy_exchange"
            if best.get("energy") is not None:
                for cell in incumbent:
                    try:
                        value = float(_at(best["energy"], cell))
                    except (TypeError, ValueError, IndexError, KeyError):
                        continue
                    if math.isfinite(value) and value > 0:
                        energy[cell] = value

    energy_mean = math.fsum(energy.values()) / max(1, len(solid))

    def local_energy(cell):
        if not energy_mean:
            return 0.0
        if cell in solid:
            return min(4.0, energy.get(cell, 0.0) / energy_mean)
        loaded = [energy.get(n, 0.0) for n in neighbors[cell] if n in solid]
        return min(4.0, 0.5 * math.fsum(loaded) / (max(1, len(loaded)) * energy_mean))

    def priority(cell, direction, stats):
        return marginal(cell, direction, stats) + 0.2 * local_energy(cell), tie[cell]

    while len(solid) > target:
        stats = section_stats()
        for cell in sorted(solid - pads, key=lambda c: priority(c, -1, stats)):
            if try_remove(cell):
                break
        else:
            raise ValueError("Connected erosion cannot reach the requested target")

    if mode == "energy_exchange":
        original = set(solid)
        added = set()
        exchanges = max(1, round(target * (0.04 if step == 1 else 0.08 if step == 3 else 0.025)))
        for _ in range(target - len(solid) + exchanges):
            frontier = {n for c in solid for n in neighbors[c] if n not in original and n not in solid}
            if not frontier:
                break
            stats = section_stats()
            for cell in sorted(frontier, key=lambda c: priority(c, 1, stats), reverse=True):
                add(cell)
                if len(solid) <= target:
                    added.add(cell)
                    break
                stats_after = section_stats()
                removable = (solid & original) - pads - added
                for other in sorted(removable, key=lambda c: priority(c, -1, stats_after)):
                    if try_remove(other):
                        added.add(cell)
                        break
                else:
                    remove(cell)
                    continue
                break
            else:
                break

    def mask_at(prefix):
        if len(prefix) == len(shape):
            return int(prefix in solid)
        return [mask_at(prefix + (i,)) for i in range(shape[len(prefix)])]

    return {"mask": mask_at(()), "params": {"algorithm": mode, "shear_weight": shear}}
