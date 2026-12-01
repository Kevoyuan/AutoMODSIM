from collections import deque
import numpy as np
from scipy.ndimage import convolve, label

def _face_graph(domain):
    """Map each domain cell's flat index to its face neighbors."""
    graph = {int(i): [] for i in np.flatnonzero(domain)}
    indices = np.arange(domain.size).reshape(domain.shape)
    for axis in range(domain.ndim):
        left = [slice(None)] * domain.ndim
        right = left.copy()
        left[axis] = slice(None, -1)
        right[axis] = slice(1, None)
        left, right = tuple(left), tuple(right)
        faces = domain[left] & domain[right]
        for a, b in zip(indices[left][faces].tolist(), indices[right][faces].tolist()):
            graph[a].append(b)
            graph[b].append(a)
    return graph


def _can_remove(solid, graph, cell):
    """Check that the remaining neighbors can still reach one another."""
    adjacent = [i for i in graph[cell] if solid[i]]
    if len(adjacent) <= 1:
        return True
    start, *rest = adjacent
    pending = set(rest)
    visited = {cell, start}
    stack = [start]
    while stack and pending:
        for i in graph[stack.pop()]:
            if solid[i] and i not in visited:
                visited.add(i)
                pending.discard(i)
                stack.append(i)
    return not pending


def _grow_connected(graph, pads, target, priority):
    """Join pad components by shortest face paths, then fill the frontier."""
    remaining = set(np.flatnonzero(pads).tolist())
    solid = {min(remaining) if remaining else min(graph, key=lambda i: (-priority[i], i))}
    remaining -= solid
    while remaining:
        parents = dict.fromkeys(solid)
        queue = deque(sorted(solid))
        while queue:
            cell = queue.popleft()
            if cell in remaining:
                break
            for neighbor in sorted(graph[cell], key=lambda i: (-priority[i], i)):
                if neighbor not in parents:
                    parents[neighbor] = cell
                    queue.append(neighbor)
        else:
            raise ValueError("domain does not connect all pads")
        while cell not in solid:
            solid.add(cell)
            remaining.discard(cell)
            cell = parents[cell]
        if len(solid) > target:
            raise ValueError("shortest pad paths exceed the target cell count")

    frontier = {i for cell in solid for i in graph[cell] if i not in solid}
    while len(solid) < target:
        if not frontier:
            raise ValueError("connected domain component is smaller than the target")
        cell = min(frontier, key=lambda i: (-priority[i], i))
        frontier.remove(cell)
        solid.add(cell)
        frontier.update(i for i in graph[cell] if i not in solid)
    result = np.zeros(pads.size, dtype=bool)
    result[list(solid)] = True
    return result


def _connected_projection(domain, pads, target, priority, graph, tie_break=None):
    """Carve low-priority cells while preserving pads and face connectivity."""
    if np.any(pads & ~domain) or not max(1, pads.sum()) <= target <= domain.sum():
        raise ValueError("invalid pads or target cell count")
    priority = np.asarray(priority).ravel()
    if label(domain)[1] == 1:
        solid = domain.ravel().copy()
        candidates = np.flatnonzero(domain & ~pads)
        if tie_break is None:
            order = candidates[np.argsort(priority[candidates], kind="stable")]
        else:
            order = candidates[np.lexsort((tie_break[candidates], priority[candidates]))]
        count = len(graph)
        while count > target:
            previous_count = count
            for cell in order:
                if solid[cell] and _can_remove(solid, graph, cell):
                    solid[cell] = False
                    count -= 1
                    if count == target:
                        break
            if count == previous_count:
                break
        if count == target:
            return solid.reshape(domain.shape)
    return _grow_connected(graph, pads.ravel(), target, priority).reshape(domain.shape)


def reference_beso_propose(request, *, radius=1.5, max_swap_frac=0.04):
    """Propose a connected BESO design using filtered mean strain energy.

    Standard sensitivity-filtered Bi-directional Evolutionary Structural
    Optimization (Huang & Xie 2007, 2010, *Finite Elements in Analysis and
    Design*) adapted to hard volume and face-connectivity constraints.
    """
    domain = np.asarray(request["domain"], dtype=bool)
    pads = np.asarray(request["pads"], dtype=bool)
    target = request["target"]
    step = request["step"]
    best = request["best"]
    graph = _face_graph(domain)
    r_int = max(1, int(np.floor(radius)))
    offsets = np.indices((2 * r_int + 1,) * domain.ndim) - r_int
    distances = np.sqrt(np.sum(offsets**2, axis=0))
    kernel = np.maximum(0.0, radius - distances)

    if best is None:
        rng = np.random.default_rng(request["seed"])
        priority = convolve(domain.astype(float), kernel, mode="constant")
        priority += 0.1 * rng.random(domain.shape)
        mask = _connected_projection(domain, pads, target, priority, graph)
    else:
        mask = np.array(best["mask"], dtype=bool)
        energy = np.asarray(best["energy"], dtype=float)
        sensitivity = (
            convolve(np.where(mask, energy, 0), kernel, mode="constant")
            / np.maximum(convolve(domain.astype(float), kernel, mode="constant"), 1e-12)
        ).ravel()
        stagnation = max(0, step - int(best["params"][0]) - 1)
        max_swaps = max(1, int(target * max_swap_frac + 1e-12))
        swap_count = min(max_swaps, max(1, 4 >> min(stagnation, 2)))
        solid = mask.ravel()
        removed, added = set(), set()
        for _ in range(swap_count):
            frontier = {
                i for cell in np.flatnonzero(solid) for i in graph[cell]
                if not solid[i] and i not in removed
            }
            if not frontier:
                break
            removable = [i for i in np.flatnonzero(solid & ~pads.ravel()) if i not in added]
            removable.sort(key=lambda i: (sensitivity[i], i))
            ranked_voids = sorted(frontier, key=lambda i: (-sensitivity[i], i))
            # Poll nearby ranks after the top-ranked single swap has failed.
            alternative = max(0, stagnation - 2)
            width = min(len(ranked_voids), 4)
            removal_rank, addition_rank = divmod(alternative, width)
            pair = None
            for cell in removable:
                if not _can_remove(solid, graph, cell):
                    continue
                choices = [
                    i for i in ranked_voids if any(solid[j] and j != cell for j in graph[i])
                ]
                if not choices:
                    continue
                pair = cell, choices[min(addition_rank, len(choices) - 1)]
                if removal_rank == 0:
                    break
                removal_rank -= 1
            if pair is None:
                break
            cell, new = pair
            solid[cell] = False
            solid[new] = True
            removed.add(cell)
            added.add(new)
    return {"mask": mask.astype(int).tolist(), "params": [step]}

def propose_design(request):
    return reference_beso_propose(request, radius=1.5, max_swap_frac=0.04)
