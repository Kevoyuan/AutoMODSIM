"""Generate connected cantilever layouts and refine them using cell energy."""

from functools import lru_cache
import random

import numpy as np


def _component(start, cells, neighbors):
    seen = {start}
    pending = [start]
    while pending:
        for cell in neighbors[pending.pop()]:
            if cell in cells and cell not in seen:
                seen.add(cell)
                pending.append(cell)
    return seen


def _bridge_value(cell, occupied, signal, axes):
    """Reward an occupied face pair that can carry load through this cell."""
    value = 0.0
    for axis in range(axes):
        before, after = list(cell), list(cell)
        before[axis] -= 1
        after[axis] += 1
        before, after = tuple(before), tuple(after)
        if before in occupied and after in occupied:
            value += 1.0 + min(signal.get(before, 0.0), signal.get(after, 0.0))
    return value


def _bridge_refinement(incumbent, pads, neighbors, priority, signal, target, batch):
    occupied = incumbent.copy()
    frontier = {n for cell in incumbent for n in neighbors[cell]} - incumbent
    additions = set()
    for _ in range(min(batch, len(frontier))):
        cell = max(sorted(frontier), key=lambda c: (
            priority[c] + 0.18 * _bridge_value(c, occupied, signal, 3)
        ))
        frontier.remove(cell)
        occupied.add(cell)
        additions.add(cell)

    removable = occupied - pads - additions
    while len(occupied) > target and removable:
        cell = min(sorted(removable), key=lambda c: (
            priority[c] + 0.18 * _bridge_value(c, occupied, signal, 3)
        ))
        removable.remove(cell)
        occupied.remove(cell)
        if len(_component(min(occupied), occupied, neighbors)) != len(occupied):
            occupied.add(cell)
    return occupied if len(occupied) <= target else incumbent


def _mirror_exchange(incumbent, pads, neighbors, priority, signal, width):
    """Exchange equal-sized widthwise reflection groups in a single move."""
    def reflect(cell):
        return cell[:2] + (width - 1 - cell[2],)

    domain = set(neighbors)
    if {reflect(cell) for cell in domain} != domain:
        return None
    if {reflect(cell) for cell in pads} != pads:
        return None

    def groups(cells):
        return sorted({
            tuple(sorted({cell, reflect(cell)}))
            for cell in cells if reflect(cell) in cells
        })

    # Count axial load paths incident to exchanged cells, once per face.
    def axial_support(group, solid):
        faces = {
            tuple(sorted((cell, n)))
            for cell in group for n in neighbors[cell]
            if n[0] != cell[0] and n in solid
        }
        return sum(
            1 + max(signal.get(a, 0.0), signal.get(b, 0.0))
            for a, b in sorted(faces)
        )

    void = domain - incumbent
    frontier = {n for cell in incumbent for n in neighbors[cell]} - incumbent
    additions = [group for group in groups(void) if frontier.intersection(group)]
    donors = groups(incumbent - pads)
    removal_support = {group: axial_support(group, incumbent) for group in donors}
    candidates = []
    for add in additions:
        for remove in donors:
            if len(add) != len(remove):
                continue
            trial = (incumbent - set(remove)) | set(add)
            gain = sum(priority[c] for c in add) - sum(priority[c] for c in remove)
            gain += 0.15 * (axial_support(add, trial) - removal_support[remove])
            candidates.append((gain, add, remove))

    # Prefer bilateral moves when the domain has room for a mirrored pair.
    for _, add, remove in sorted(candidates, key=lambda x: (len(x[1]), x[0]), reverse=True):
        trial = (incumbent - set(remove)) | set(add)
        if len(_component(min(trial), trial, neighbors)) == len(trial):
            return trial
    return None


def _section_exchange(incumbent, pads, neighbors, signal, shape):
    """Search one- and two-cell exchanges using net sectional flexibility."""
    sections = [set() for _ in range(shape[0])]
    for x, y in incumbent:
        sections[x].add(y)

    @lru_cache(maxsize=None)
    def flexibility(x, rows):
        if not rows:
            return float("inf")
        count = len(rows)
        center = sum(rows) / count
        inertia = count / 12 + sum((row - center)**2 for row in rows)
        moment = (shape[0] - x - 0.5) / shape[0]
        return shape[1]**3 * moment**2 / (12 * inertia) + 0.25 * shape[1] / count

    baseline = [flexibility(x, tuple(sorted(rows))) for x, rows in enumerate(sections)]
    donors = sorted(incumbent - pads)
    void = set(neighbors) - incumbent
    inferred = {}
    for cell in void:
        axial = [signal[n] for n in neighbors[cell] if n[0] != cell[0] and n in signal]
        inferred[cell] = sum(axial) / len(axial) if axial else 0.0

    def gain(additions, removals):
        changed = {}
        for x, y in additions:
            changed.setdefault(x, sections[x].copy()).add(y)
        for x, y in removals:
            changed.setdefault(x, sections[x].copy()).remove(y)
        if any(not rows for rows in changed.values()):
            return float("-inf")
        stiffness = sum(
            baseline[x] - flexibility(x, tuple(sorted(rows)))
            for x, rows in changed.items()
        )
        return stiffness + 0.20 * (
            sum(inferred[c] for c in additions) - sum(signal[c] for c in removals)
        )

    frontier = {n for c in incumbent for n in neighbors[c]} & void
    candidates = sorted(
        ((gain((add,), (remove,)), add, remove) for add in frontier for remove in donors),
        reverse=True,
    )
    starts = []
    best_gain, best_trial = float("-inf"), incumbent
    for score, add, remove in candidates:
        trial = (incumbent - {remove}) | {add}
        if len(_component(min(trial), trial, neighbors)) == len(trial):
            starts.append((add, remove, trial))
            if len(starts) == 1:
                best_gain, best_trial = score, trial
            if len(starts) == 8:
                break

    for add, remove, trial in starts:
        next_frontier = ({n for c in trial for n in neighbors[c]} & void) - {add}
        for extra in sorted(next_frontier):
            for donor in donors:
                if donor == remove:
                    continue
                score = gain((add, extra), (remove, donor))
                if score > best_gain:
                    candidate = (trial - {donor}) | {extra}
                    if len(_component(min(candidate), candidate, neighbors)) == len(candidate):
                        best_gain, best_trial = score, candidate
    return best_trial


def propose_design(request):
    domain = np.asarray(request["domain"], dtype=bool)
    pads = set(map(tuple, np.argwhere(request["pads"])))
    cells = set(map(tuple, np.argwhere(domain)))
    target = int(request["target"])
    step = int(request["step"])
    rng = random.Random(int(request["seed"]) + 104729 * step)
    neighbors = {}
    for cell in sorted(cells):
        adjacent = []
        for axis in range(domain.ndim):
            for offset in (-1, 1):
                point = list(cell)
                point[axis] += offset
                point = tuple(point)
                if point in cells:
                    adjacent.append(point)
        neighbors[cell] = adjacent

    # Development cantilevers span axis 0 and bend primarily along axis 1.
    height = max(1, domain.shape[1] - 1)
    span = max(1, domain.shape[0] - 1)
    slices = {}
    for cell in sorted(cells):
        slices.setdefault(cell[0], []).append(cell[1])
    priority = {}
    for cell in sorted(cells):
        low, high = min(slices[cell[0]]), max(slices[cell[0]])
        fiber = abs(2 * cell[1] - low - high) / height
        moment = 1 - cell[0] / span
        if domain.ndim == 3:
            width = max(1, domain.shape[2] - 1)
            web = 1 - abs(2 * cell[2] - width) / width
        else:
            web = 1 - fiber
        priority[cell] = (
            (0.25 + moment) * fiber**2
            + (0.20 + 0.30 * (1 - moment)) * web
            + 0.012 * rng.random()
        )

    best = request.get("best")
    incumbent = set(map(tuple, np.argwhere(best["mask"]))) if best else set()
    if incumbent:
        raw = best.get("energy")
        energy = np.asarray(raw, dtype=float) if raw is not None else np.empty(0)
        if energy.size == domain.size:
            energy = energy.reshape(domain.shape)
        else:
            energy = np.zeros(domain.shape)
        values = {cell: max(0.0, float(energy[cell])) for cell in incumbent}
        scale = max(np.median(list(values.values())), 1e-30)
        signal = {cell: np.log1p(value / scale) for cell, value in values.items()}
        for cell in sorted(cells):
            local = [signal[n] for n in neighbors[cell] if n in signal]
            inferred = sum(local) / len(local) if local else 0.0
            priority[cell] += 0.22 * signal.get(cell, inferred)
        batch = max(1, round(target * (0.035 if step % 2 else 0.075)))
        if domain.ndim == 3:
            occupied = None
            if step >= 4 and len(incumbent) <= target:
                occupied = _mirror_exchange(
                    incumbent, pads, neighbors, priority, signal, domain.shape[2]
                )
            if occupied is None:
                occupied = _bridge_refinement(
                    incumbent, pads, neighbors, priority, signal, target, batch
                )
            protected = pads
        elif domain.ndim == 2 and step >= 4 and len(incumbent) == target:
            occupied = _section_exchange(incumbent, pads, neighbors, signal, domain.shape)
            protected = pads
        else:
            occupied = incumbent.copy()
            frontier = {n for c in occupied for n in neighbors[c]} - occupied
            additions = sorted(frontier, key=priority.__getitem__, reverse=True)[:batch]
            occupied.update(additions)
            protected = pads | set(additions)
    else:
        occupied = _component(min(pads or cells), cells, neighbors)
        protected = pads

    # Remove low-value cells only when all remaining cells stay connected.
    for cell in sorted(occupied - protected, key=priority.__getitem__):
        if len(occupied) <= target:
            break
        occupied.remove(cell)
        if occupied and len(_component(min(occupied), occupied, neighbors)) != len(occupied):
            occupied.add(cell)
    if len(occupied) > target and incumbent:
        occupied = incumbent

    mask = np.zeros(domain.shape, dtype=int)
    for cell in occupied:
        mask[cell] = 1
    return {"mask": mask.tolist()}
