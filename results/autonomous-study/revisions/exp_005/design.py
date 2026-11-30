"""Cantilever proposals scored on longitudinal fibers and transverse web continuity."""

from itertools import product
from math import isfinite
from random import Random


def _at(array, cell):
    for index in cell:
        array = array[index]
    return array


def propose_design(request):
    domain = request["domain"]
    problem = request["problem"]
    shape = tuple(problem["shape"])
    cells = list(product(*(range(size) for size in shape)))
    allowed = {cell for cell in cells if _at(domain, cell)}
    pads = {cell for cell in cells if _at(request["pads"], cell)}
    target = int(request["target"])
    step = int(request["step"])
    rng = Random(f'{request["seed"]}:{step}')
    tie = {cell: rng.random() for cell in cells}
    if not allowed or not pads <= allowed or target < max(1, len(pads)):
        raise ValueError("No solid can satisfy the pad and occupancy constraints")

    neighbors = {}
    for cell in sorted(allowed):
        adjacent = []
        for axis in range(len(shape)):
            for offset in (-1, 1):
                other = cell[:axis] + (cell[axis] + offset,) + cell[axis + 1:]
                if other in allowed:
                    adjacent.append(other)
        neighbors[cell] = tuple(adjacent)

    def component(solid, start):
        seen = {start}
        stack = [start]
        while stack:
            for other in neighbors[stack.pop()]:
                if other in solid and other not in seen:
                    seen.add(other)
                    stack.append(other)
        return seen

    if pads:
        full = component(allowed, min(pads))
    else:
        remaining = allowed.copy()
        full = set()
        while remaining:
            region = component(remaining, min(remaining))
            if len(region) > len(full):
                full = region
            remaining -= region
    if not pads <= full:
        raise ValueError("Pads are in distinct domain components")

    # The development loads bend along axis 1, with the mounting pad at
    # one longitudinal end. Orient the moment arm using pad face coverage.
    left = sum(cell[0] == 0 for cell in pads)
    right = sum(cell[0] == shape[0] - 1 for cell in pads)
    reverse = right > left
    depth = shape[1]
    center = (depth - 1) / 2
    cell_inertia = 1 / 12
    slices = [{cell for cell in full if cell[0] == x} for x in range(shape[0])]
    interfaces = [
        [(cell, (x + 1,) + cell[1:]) for cell in sorted(section)
         if (x + 1,) + cell[1:] in full]
        for x, section in enumerate(slices[:-1])
    ]
    reference_area = max(map(len, slices))
    reference_inertia = reference_area * depth ** 2 / 12
    spacing = problem.get("spacing", 1)
    if isinstance(spacing, (list, tuple)):
        aspect = (spacing[0] / spacing[1]) ** 2
    else:
        aspect = 1.0

    def cut_cost(solid, x):
        fibers = [a[1] - center for a, b in interfaces[x] if a in solid and b in solid]
        count = len(fibers)
        lever = (x + 0.5) if reverse else (shape[0] - x - 1.5)
        moment_weight = aspect * (lever / depth) ** 2
        if not count:
            return 100 * (1 + moment_weight)
        centroid = sum(fibers) / count
        inertia = sum((y - centroid) ** 2 for y in fibers) + count * cell_inertia
        # Central fibers contribute more to the transverse shear path.
        shear_area = sum(1 - (y / (depth / 2)) ** 2 for y in fibers)
        return moment_weight * reference_inertia / inertia + 0.6 * reference_area / shear_area

    # Shear transfer also requires transverse faces connecting bending fibers.
    # Treat consecutive transverse interfaces as bottlenecks in series and
    # weight the central interfaces where beam shear flow is greatest.
    web_interfaces = []
    for section in slices:
        by_level = [[] for _ in range(depth - 1)]
        for cell in sorted(section):
            other = (cell[0], cell[1] + 1) + cell[2:]
            if other in section:
                by_level[cell[1]].append((cell, other))
        web_interfaces.append([
            (pairs, (1 - ((level + 0.5 - center) / (depth / 2)) ** 2) ** 2)
            for level, pairs in enumerate(by_level) if pairs
        ])

    def web_cost(solid, x):
        cost = 0.0
        for pairs, weight in web_interfaces[x]:
            count = sum(a in solid and b in solid for a, b in pairs)
            # A half-face regularizer keeps local detours possible.
            cost += weight * ((len(pairs) + 0.5) / (count + 0.5) - 1)
        return 0.45 * cost / max(1, depth - 1)

    def affected(cell):
        return range(max(0, cell[0] - 1), min(shape[0] - 1, cell[0] + 1))

    def delta(solid, cell):
        cuts = affected(cell)
        before = web_cost(solid, cell[0]) + sum(cut_cost(solid, x) for x in cuts)
        solid.symmetric_difference_update((cell,))
        after = web_cost(solid, cell[0]) + sum(cut_cost(solid, x) for x in cuts)
        solid.symmetric_difference_update((cell,))
        return after - before

    def ranked_removals(solid, energy_penalty):
        return sorted(
            solid - pads,
            key=lambda cell: (delta(solid, cell) + energy_penalty.get(cell, 0), tie[cell]),
        )

    def trim(solid):
        # Backtrack only if a connected deletion sequence stalls before the cap.
        if len(solid) <= target:
            return solid
        for cell in ranked_removals(solid, {}):
            smaller = solid - {cell}
            if len(component(smaller, min(smaller))) == len(smaller):
                result = trim(smaller)
                if result is not None:
                    return result
        return None

    best = request.get("best")
    incumbent = {_cell for _cell in cells if _at(best["mask"], _cell)} if best else set()
    valid_best = (incumbent and pads <= incumbent <= full and len(incumbent) <= target
                  and len(component(incumbent, min(incumbent))) == len(incumbent))
    moves = 0
    if valid_best:
        solid = incumbent.copy()
        raw = best.get("energy")
        energy = {}
        if raw is not None:
            for cell in incumbent:
                try:
                    value = float(_at(raw, cell))
                except (IndexError, KeyError, TypeError, ValueError):
                    continue
                if isfinite(value):
                    energy[cell] = max(0.0, value)
        positive = sorted(value for value in energy.values() if value > 0)
        scale = positive[len(positive) // 2] if positive else 1.0
        # Later attempts on the same incumbent explore larger exchanges.
        best_step = int((best.get("params") or {}).get("step", 0))
        age = max(1, step - best_step)
        batch = min(3 + 2 * (age - 1), max(1, target // 8))
        penalty = {cell: 0.35 * min(value / scale, 4.0) for cell, value in energy.items()}
        for _ in range(batch):
            frontier = {other for cell in solid for other in neighbors[cell]
                        if other not in solid and other in full and other not in incumbent}

            def addition_rank(cell):
                adjacent = [penalty[n] for n in neighbors[cell] if n in penalty]
                benefit = sum(adjacent) / len(adjacent) if adjacent else 0.0
                return delta(solid, cell) - benefit, tie[cell]

            ranked = sorted(frontier, key=addition_rank)
            chosen = None
            if len(solid) < target and ranked:
                chosen = solid | {ranked[0]}
            else:
                best_exchange = float("inf")
                for index, added in enumerate(ranked):
                    if index >= 8 and chosen is not None:
                        break
                    grown = solid | {added}
                    addition_cost, _ = addition_rank(added)
                    removable = incumbent & (solid - pads)
                    removal_costs = {
                        cell: delta(grown, cell) + penalty.get(cell, 0)
                        for cell in removable
                    }
                    for removed in sorted(removable, key=lambda cell: (removal_costs[cell], tie[cell])):
                        exchange_cost = addition_cost + removal_costs[removed]
                        if exchange_cost >= best_exchange:
                            break
                        candidate = grown - {removed}
                        if len(component(candidate, added)) == len(candidate):
                            chosen = candidate
                            best_exchange = exchange_cost
                            break
            if chosen is None:
                break
            solid = chosen
            moves += 1
    else:
        solid = trim(full)
        if solid is None:
            raise ValueError("Cannot connect the pads within the occupancy cap")

    def mask(prefix=()):
        if len(prefix) == len(shape):
            return int(prefix in solid)
        return [mask(prefix + (index,)) for index in range(shape[len(prefix)])]

    return {"mask": mask(), "params": {"step": step, "exchanges": moves}}
