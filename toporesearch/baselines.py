"""Standalone proposal baselines and masked-domain density optimization."""

from collections import deque
from inspect import getsource
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import convolve, label
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from .engine import save
from .fem import _fixed_dof_mask, _loaded_face_nodes, evaluate, operators, traction_on_faces
from .problems import mesh, validate
from .simp import SIMP
from .strategies import generate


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


expert_beso_propose = reference_beso_propose


def parametric_search_propose(request):
    """Explore a Latin hypercube, then poll coordinates around the incumbent."""
    lower = np.array([0.15, -0.2, 0.2])
    upper = np.array([1.4, 0.5, 1.3])
    # Preserve generate()'s parameter ordering: flange, taper, web.
    step = request["step"]
    best = request["best"]
    size = 8
    block = step // size
    rng = np.random.default_rng([request["seed"], block])
    strata = np.column_stack([rng.permutation(size) for _ in range(3)])
    exploration = lower + (upper - lower) * (strata + rng.random(strata.shape)) / size
    candidates = list(np.roll(exploration, -(step % size), axis=0))
    if step >= size and best is not None:
        incumbent = np.asarray(best["params"], dtype=float)
        cycle, direction = divmod(step - size, 6)
        moves = np.repeat(np.eye(3), 2, axis=0) * np.tile([1, -1], 3)[:, None]
        offsets = moves * (upper - lower) * (0.25 * 0.5**min(cycle, 12))
        candidates[:0] = [
            np.clip(incumbent + delta, lower, upper)
            for delta in np.roll(offsets, -direction, axis=0)
        ]
    fallback = None
    for params in candidates:
        mask = generate(request, params)
        if label(mask)[1] == 1:
            fallback = mask, params
            if best is None or not np.array_equal(mask, best["mask"]):
                break
    if fallback is None and best is not None:
        return {"mask": best["mask"], "params": best["params"]}
    if fallback is None:
        mask, params = generate(request, candidates[0]), candidates[0]
    else:
        mask, params = fallback
    return {"mask": mask.astype(int).tolist(), "params": params.tolist()}


def make_reference_beso_source(radius=1.5, max_swap_frac=0.04):
    """Build standalone Reference BESO source for isolated worker execution."""
    return (
        "from collections import deque\nimport numpy as np\n"
        "from scipy.ndimage import convolve, label\n\n"
        + "\n\n".join(
            getsource(func)
            for func in (_face_graph, _can_remove, _grow_connected, _connected_projection,
                         reference_beso_propose)
        )
        + f"\ndef propose_design(request):\n    return reference_beso_propose(request, radius={float(radius)!r}, max_swap_frac={float(max_swap_frac)!r})\n"
    )


REFERENCE_BESO_SOURCE = make_reference_beso_source()
EXPERT_BESO_SOURCE = REFERENCE_BESO_SOURCE
PARAMETRIC_SEARCH_SOURCE = (
    "import numpy as np\nfrom scipy.ndimage import label\n\n"
    + getsource(generate) + "\n\n" + getsource(parametric_search_propose)
    + "\npropose_design = parametric_search_propose\n"
)


class GeneralSIMP(SIMP):
    """Filtered SIMP on active 3D voxels with passive solid pads.

    Design and physical density vectors are indexed in domain order.
    Elasticity, sensitivities and the OC update use the rectangular solver's
    routines with compact cell ownership and a domain-only filter.
    """

    def __init__(self, problem, *, radius=1.5, power=3.0, floor=1e-3):
        domain = problem.domain()
        pads = problem.pads()
        if (domain.ndim != 3 or not 1 <= radius <= 4 or not 1 <= power <= 5
                or not 0 < floor < 1):
            raise ValueError("invalid SIMP domain or parameters")
        validate(problem, domain)
        self.problem, self.power, self.floor = problem, power, floor
        self.domain = domain
        self.shape = problem.shape
        self.target = problem.fraction
        self.graph = _face_graph(domain)
        self.neighbor_count = np.zeros(domain.size, dtype=int)
        for cell, neighbors in self.graph.items():
            self.neighbor_count[cell] = len(neighbors)
        self.pad = pads[domain]
        self.free_density = ~self.pad
        self.ncells = int(domain.sum())
        self.H = self._density_filter(radius)
        self.dv = np.asarray(self.H.T @ self.free_density.astype(float)) / self.ncells
        self.dv[self.pad] = 0

        points, cells, owners = mesh(domain, problem.spacing)
        self.owners = np.searchsorted(np.flatnonzero(domain), owners)
        B, D, volume = operators(points, cells, problem.young, problem.poisson)
        self.ke = (B.transpose(0, 2, 1) @ D @ B) * volume[:, None, None]
        dofs = (cells[:, :, None] * 3 + np.arange(3)).reshape(len(cells), -1)
        free = _fixed_dof_mask(problem, points, cells)
        self.n = int(free.sum())
        local = np.full(points.size, -1, dtype=int)
        local[free] = np.arange(self.n)
        self.ld = local[dofs]
        width = self.ld.shape[1]
        rows = np.repeat(self.ld, width, axis=1)
        cols = np.tile(self.ld, (1, width))
        self.valid = (rows >= 0) & (cols >= 0)
        self.rr, self.cc = rows[self.valid], cols[self.valid]
        loaded_faces = _loaded_face_nodes(problem, points, cells)
        self.F = np.column_stack([
            traction_on_faces(points, loaded_faces, -problem.force, axis)[free]
            for axis in problem.load_axes
        ])

    def _density_filter(self, radius):
        coords = np.argwhere(self.domain)
        tree = cKDTree(coords)
        distances = tree.sparse_distance_matrix(tree, radius, output_type="coo_matrix")
        rows, cols = distances.row, distances.col
        keep = (self.free_density[rows] & self.free_density[cols]) | (rows == cols)
        rows, cols = rows[keep], cols[keep]
        weights = radius - distances.data[keep]
        normalizers = np.bincount(rows, weights=weights, minlength=self.ncells)
        return coo_matrix(
            (weights / normalizers[rows], (rows, cols)),
            shape=(self.ncells, self.ncells),
        ).tocsr()

    def project(self, density):
        density = np.asarray(density, dtype=float)
        if density.shape != (self.ncells,) or not np.isfinite(density).all():
            raise ValueError("expected finite density for each active voxel")
        priority = np.zeros(self.shape)
        # Discard roundoff in tied densities for consistent initial projections.
        priority[self.domain] = np.round(density, 12)
        mask = _connected_projection(
            self.domain, self.problem.pads(), int(self.ncells * self.target),
            priority, self.graph, self.neighbor_count,
        )
        return validate(self.problem, mask)


def optimize_general_simp(problem, out, iterations):
    """Run masked-domain SIMP and independently evaluate each binary projection."""
    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    solver = GeneralSIMP(problem)
    x = solver.initial()
    out = Path(out)
    out.mkdir()
    trace, best = [], None
    for step in range(iterations):
        start = time.monotonic()
        value, dc, density, loads = solver.solve(x)
        metrics, fields = evaluate(problem, solver.project(density))
        if not metrics["feasible"]:
            raise ArithmeticError("infeasible binary projection")
        trace.append(dict(
            step=step, soft_fem_calls=1, binary_fem_calls=1, soft_compliance=value,
            soft_by_load=loads.tolist(), soft_fraction=float(density.mean()),
            binary_compliance=metrics["compliance"], seconds=time.monotonic() - start,
        ))
        save(out / "trace.json", trace)
        if best is None or metrics["compliance"] < best["compliance"]:
            best = metrics
            np.savez_compressed(out / "best.npz", **fields)
            save(out / "best.json", best)
        if step + 1 < iterations:
            x = solver.update(x, dc)
    result = dict(
        method="general_simp", soft_fem_calls=iterations, binary_fem_calls=iterations,
        total_fem_calls=2 * iterations, best=best,
    )
    save(out / "summary.json", result)
    return result
