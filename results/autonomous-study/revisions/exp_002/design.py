from itertools import product
from math import isfinite
from random import Random


def _cells(values, prefix=()):
    if isinstance(values, (list, tuple)):
        for index, value in enumerate(values):
            yield from _cells(value, prefix + (index,))
    else:
        yield prefix, values


def propose_design(request):
    domain = dict(_cells(request["domain"]))
    available = {cell for cell, value in domain.items() if value}
    pads = {cell for cell, value in _cells(request["pads"]) if value}
    dimensions = len(next(iter(available)))
    target = int(request["target"])
    step = int(request["step"])
    rng = Random(int(request["seed"]) + 104729 * step)
    tie = {cell: rng.random() for cell in sorted(available)}

    neighbors = {}
    for cell in available:
        faces = []
        for axis, offset in product(range(dimensions), (-1, 1)):
            face = list(cell)
            face[axis] += offset
            face = tuple(face)
            if face in available:
                faces.append(face)
        neighbors[cell] = faces

    def component(solid, root):
        seen = {root}
        pending = [root]
        while pending:
            for face in neighbors[pending.pop()]:
                if face in solid and face not in seen:
                    seen.add(face)
                    pending.append(face)
        return seen

    root = min(pads or available)
    available = component(available, root)
    groups = {}
    for cell in sorted(available):
        groups.setdefault(cell[0], []).append(cell)
    spacing = request["problem"].get("spacing", 1)
    if isinstance(spacing, (int, float)):
        spacing = [spacing] * dimensions
    dx, dy = spacing[:2]
    tip = max(cell[0] for cell in pads or available)
    web_faces = {
        x: [(cell, face) for cell in group for face in neighbors[cell]
            if face[1] == cell[1] + 1]
        for x, group in groups.items()
    }

    def section_cost(x, solid):
        rows = [cell[1] for cell in groups[x] if cell in solid]
        if not rows:
            return 1e6
        count = len(rows)
        center = sum(rows) / count
        inertia = (sum((row - center) ** 2 for row in rows) + count / 12) * dy**2
        web = sum(a in solid and b in solid for a, b in web_faces[x])
        moment = max(0.5, tip - x + 0.5) * dx
        return moment**2 / inertia + 3.0 / (0.25 * count + web)

    def connected(solid):
        return root in solid and len(component(solid, root)) == len(solid)

    best = request.get("best")
    incumbent = {cell for cell, value in _cells(best["mask"]) if value} if best else set()
    use_incumbent = (
        pads <= incumbent <= available and len(incumbent) == min(target, len(available))
        and connected(incumbent)
    )
    if use_incumbent:
        solid = incumbent.copy()
    else:
        solid = available.copy()
        while len(solid) > target:
            costs = {x: section_cost(x, solid) for x in groups}
            ranked = sorted(
                solid - pads,
                key=lambda cell: (
                    section_cost(cell[0], solid - {cell}) - costs[cell[0]], tie[cell]
                ),
            )
            for cell in ranked:
                if connected(solid - {cell}):
                    solid.remove(cell)
                    break
            else:
                raise ValueError("Cannot trim the pad-containing solid to the target")

    if use_incumbent:
        energies = {}
        for cell, value in _cells(best.get("energy")):
            if cell in incumbent and isinstance(value, (int, float)) and isfinite(value):
                energies[cell] = max(0.0, value)
        positive = sorted(value for value in energies.values() if value > 0)
        scale = positive[len(positive) // 2] if positive else 1.0

        def sensitivity(cell):
            if cell in incumbent:
                return min(4.0, energies.get(cell, 0.0) / scale)
            adjacent = [energies[face] / scale for face in neighbors[cell] if face in energies]
            return min(4.0, sum(adjacent) / len(adjacent)) if adjacent else 0.0

        sensitivity_by_cell = {cell: sensitivity(cell) for cell in available}
        costs = {x: section_cost(x, solid) for x in groups}
        weight = (0.15, 0.5, 1.0, 0.3)[(step - 1) % 4]
        cost_scale = sum(costs.values()) / len(solid)
        # Compare complete exchanges, including the interaction within a section.
        ranked = []
        for add in available - solid:
            if not any(face in solid for face in neighbors[add]):
                continue
            grown = solid | {add}
            for remove in solid - pads:
                changed = {add[0], remove[0]}
                candidate = grown - {remove}
                delta = sum(section_cost(x, candidate) - costs[x] for x in changed)
                delta += weight * cost_scale * (
                    sensitivity_by_cell[remove] - sensitivity_by_cell[add]
                )
                ranked.append((delta, tie[add], tie[remove], add, remove))
        previous_step = (best.get("params") or {}).get("step", 0)
        # Widen the neighborhood explored when the controller keeps the same best.
        skip = max(0, step - previous_step - 1)
        for _, _, _, add, remove in sorted(ranked):
            candidate = (solid | {add}) - {remove}
            if connected(candidate):
                if skip == 0:
                    solid = candidate
                    break
                skip -= 1

    if not pads <= solid or len(solid) > target or not connected(solid):
        raise ValueError("No feasible pad-connected proposal was constructed")

    def encode(values, prefix=()):
        if isinstance(values, (list, tuple)):
            return [encode(value, prefix + (i,)) for i, value in enumerate(values)]
        return int(prefix in solid)

    return {"mask": encode(request["domain"]), "params": {"step": step}}
