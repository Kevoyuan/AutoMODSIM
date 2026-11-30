"""Cantilever proposals scored on load paths and cross-section balance."""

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
        shared = [a for a, b in interfaces[x] if a in solid and b in solid]
        fibers = [a[1] - center for a in shared]
        count = len(fibers)
        lever = (x + 0.5) if reverse else (shape[0] - x - 1.5)
        moment_weight = aspect * (lever / depth) ** 2
        if not count:
            return 100 * (1 + moment_weight)
        centroid = sum(fibers) / count
        inertia = sum((y - centroid) ** 2 for y in fibers) + count * cell_inertia
        # Central fibers contribute more to the transverse shear path.
        shear_weights = [1 - (y / (depth / 2)) ** 2 for y in fibers]
        shear_area = sum(shear_weights)
        bending_cost = moment_weight * reference_inertia / inertia
        shear_cost = 0.6 * reference_area / shear_area
        if len(shape) == 3 and shape[2] > 1:
            # Compare the lateral centers of the shear path and the two
            # bending resultants to the domain center at this interface.
            lateral_center = (shape[2] - 1) / 2
            lateral = [(a[2] - lateral_center) / lateral_center for a in shared]
            shear_offset = sum(z * w for z, w in zip(lateral, shear_weights)) / shear_area
            flange_offsets = []
            for side in (-1, 1):
                weights = [max(0.0, side * (y - centroid)) for y in fibers]
                total = sum(weights)
                if total:
                    flange_offsets.append(sum(z * w for z, w in zip(lateral, weights)) / total)
            flange_imbalance = sum(offset ** 2 for offset in flange_offsets) / 2
            return (bending_cost * (1 + 0.5 * flange_imbalance)
                    + shear_cost * (1 + 0.5 * shear_offset ** 2))
        return bending_cost + shear_cost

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

        def addition_benefit(cell, removed=None):
            if len(shape) != 2:
                adjacent = [penalty[n] for n in neighbors[cell] if n in penalty]
                return sum(adjacent) / len(adjacent) if adjacent else 0.0
            # Reward closing an exposed face on a loaded cell. As other faces
            # close within the batch, the next closure has diminishing value.
            benefit = 0.0
            for other in neighbors[cell]:
                if other == removed or other not in solid or other not in penalty:
                    continue
                available_faces = len(neighbors[other])
                occupied_faces = sum(n in solid for n in neighbors[other])
                occupied_faces -= removed in neighbors[other]
                benefit += penalty[other] * (available_faces - occupied_faces) / available_faces
            return benefit

        for _ in range(batch):
            frontier = {other for cell in solid for other in neighbors[cell]
                        if other not in solid and other in full and other not in incumbent}

            def addition_rank(cell):
                return delta(solid, cell) - addition_benefit(cell), tie[cell]

            ranked = sorted(frontier, key=addition_rank)
            chosen = None
            if len(shape) == 2 and len(solid) == target:
                # Rank complete swaps so a promising addition cannot force an
                # expensive removal or receive credit for reinforcing it.
                best_rank = (float("inf"), 0.0, 0.0)
                for added in ranked[:10]:
                    add_cost = delta(solid, added)
                    grown = solid | {added}
                    for removed in (solid & incumbent) - pads:
                        cost = (add_cost + delta(grown, removed)
                                + penalty.get(removed, 0.0)
                                - addition_benefit(added, removed))
                        rank = (cost, tie[added], tie[removed])
                        if rank < best_rank:
                            candidate = grown - {removed}
                            if len(component(candidate, added)) == len(candidate):
                                chosen, best_rank = candidate, rank
                if chosen is not None:
                    solid = chosen
                    moves += 1
                    continue
            for added in ranked:
                if len(solid) < target:
                    chosen = solid | {added}
                    break
                grown = solid | {added}
                removable = [cell for cell in ranked_removals(grown, penalty)
                             if cell in incumbent]
                for removed in removable:
                    candidate = grown - {removed}
                    if len(component(candidate, added)) == len(candidate):
                        chosen = candidate
                        break
                if chosen is not None:
                    break
            if chosen is None:
                break
            solid = chosen
            moves += 1

        if len(shape) == 3 and moves and len(solid) == target:
            # A longitudinal pair can establish a shared face even when
            # neither cell offers much stiffness on its own.
            frontier = {other for cell in solid for other in neighbors[cell]
                        if other not in solid and other not in incumbent}
            vacant = full - solid - incumbent
            pairs = []
            for first in vacant:
                second = (first[0] + 1,) + first[1:]
                if second not in vacant or (first not in frontier and second not in frontier):
                    continue
                grown = solid | {first}
                cost = (delta(solid, first) + delta(grown, second)
                        - addition_benefit(first) - addition_benefit(second))
                pairs.append((cost, tie[first], tie[second], first, second))

            best_pair = None
            best_cost = 0.0
            for add_cost, _, _, first, second in sorted(pairs)[:8]:
                grown = solid | {first, second}
                removals = [cell for cell in ranked_removals(grown, penalty)
                            if cell in incumbent][:8]
                for index, removed in enumerate(removals):
                    first_cost = delta(grown, removed) + penalty.get(removed, 0.0)
                    smaller = grown - {removed}
                    for other in removals[index + 1:]:
                        cost = (add_cost + first_cost + delta(smaller, other)
                                + penalty.get(other, 0.0))
                        if cost < best_cost:
                            candidate = smaller - {other}
                            if len(component(candidate, first)) == len(candidate):
                                best_pair, best_cost = candidate, cost
            if best_pair is not None:
                solid = best_pair
                moves += 2
    else:
        solid = trim(full)
        if solid is None:
            raise ValueError("Cannot connect the pads within the occupancy cap")

    def mask(prefix=()):
        if len(prefix) == len(shape):
            return int(prefix in solid)
        return [mask(prefix + (index,)) for index in range(shape[len(prefix)])]

    return {"mask": mask(), "params": {"step": step, "exchanges": moves}}
