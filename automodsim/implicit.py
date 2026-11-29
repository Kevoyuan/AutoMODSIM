"""Optional implicit 3D geometry -> PhysicsNeMo mesh -> CPU elasticity study.

The fixed voxel autoresearch benchmark remains unchanged. This is a separate
physical design family with independent, geometry-aware volume accounting.
"""
import argparse
from dataclasses import dataclass
from importlib.metadata import version
from itertools import combinations, product
import json
from pathlib import Path
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .fem import solve_mesh
from .problems import CASES
from .engine import save

PROBLEM = CASES["cantilever_3d"]


@dataclass(frozen=True)
class EllipticHole:
    rx: float
    ry: float

    def validate(self, size):
        if not (np.isfinite([self.rx, self.ry]).all()
                and 0 < self.rx < size[0] / 2 - 0.5
                and 0 < self.ry < size[1] / 2 - 0.5):
            raise ValueError("ellipse must preserve end faces and minimum 0.5 mm side walls")

    def analytic_volume(self, size):
        return float(np.prod(size) - np.pi * self.rx * self.ry * size[2])

    def level_set(self, x, size):
        import torch
        c = x.new_tensor(size[:2] / 2)
        r = x.new_tensor([self.rx, self.ry])
        return (1 - torch.linalg.vector_norm((x[..., :2] - c) / r, dim=-1)) * min(self.rx, self.ry)


def dimensions(problem):
    if len(problem.shape) != 3 or not problem.domain().all():
        raise ValueError("implicit backend currently supports rectangular 3D domains")
    return np.asarray(problem.shape, dtype=float) * problem.spacing


def generate_physicsnemo(problem, shape, h, seed=0):
    """PhysicsNeMo 26.11 API: generate tetrahedra on CPU, not a surface-only mesh."""
    import torch
    from physicsnemo.mesh.generate import mesh_implicit_domain

    size = dimensions(problem)
    shape.validate(size)
    if not np.isfinite(h) or h <= 0:
        raise ValueError("mesh spacing must be finite and positive")
    def phi(x):
        # Negative in material, positive in the removed regions. The fields
        # are implicit level sets, not necessarily Euclidean signed distances.
        return shape.level_set(x, size)

    corners = torch.tensor(list(product(*[(0.0, s) for s in size])),
                           dtype=torch.float64, device="cpu")
    result = mesh_implicit_domain(
        phi, ([0.0] * 3, size.tolist()), h=h, device="cpu",
        dtype=torch.float64, feature_points=corners, seed=seed,
    )
    return result.points.detach().cpu().numpy(), result.cells.detach().cpu().numpy()


def validate_volume_mesh(points, cells, size):
    """Validate nondegenerate, face-connected tetrahedra and full end pads."""
    points = np.asarray(points, dtype=float).copy()
    raw = np.asarray(cells)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.isfinite(points).all() or raw.ndim != 2
            or raw.shape[1] != 4 or not len(raw)
            or not np.issubdtype(raw.dtype, np.integer)):
        raise ValueError("expected finite 3D points and integer tetrahedra")
    cells = raw.astype(np.int64, copy=False)
    if cells.min() < 0 or cells.max() >= len(points):
        raise ValueError("tetrahedral index out of bounds")
    if len(np.unique(cells)) != len(points):
        raise ValueError("unused mesh vertices")
    if len(np.unique(np.sort(cells, axis=1), axis=0)) != len(cells):
        raise ValueError("duplicate tetrahedron")
    tol = 1e-8 * max(size)
    if np.any(points < -tol) or np.any(points > size + tol):
        raise ValueError("mesh outside physical design bounds")
    # Snap roundoff only; do not move a missing or rounded end face.
    for axis in range(3):
        points[np.abs(points[:, axis]) <= tol, axis] = 0.0
        points[np.abs(points[:, axis] - size[axis]) <= tol, axis] = size[axis]
    verts = points[cells]
    volume = np.abs(np.linalg.det(verts[:, 1:] - verts[:, :1])) / 6
    if not np.all(volume > 1e-14 * np.prod(size)):
        raise ValueError("degenerate tetrahedron")
    faces = np.sort(cells[:, list(combinations(range(4), 3))].reshape(-1, 3), axis=1)
    unique, inv, counts = np.unique(faces, axis=0, return_inverse=True, return_counts=True)
    if counts.max() > 2:
        raise ValueError("non-manifold tetrahedral face")
    order = np.argsort(inv, kind="stable")
    starts = np.cumsum(counts) - counts
    shared = starts[counts == 2]
    first, second = order[shared] // 4, order[shared + 1] // 4
    graph = coo_matrix((np.ones(len(first)), (first, second)),
                       shape=(len(cells), len(cells))).tocsr()
    if connected_components(graph, directed=False, return_labels=False) != 1:
        raise ValueError("mesh is not face-connected")
    boundary = unique[counts == 1]
    face_points = points[boundary]
    areas = np.linalg.norm(np.cross(face_points[:, 1] - face_points[:, 0],
                                    face_points[:, 2] - face_points[:, 0]), axis=1) / 2
    expected = size[1] * size[2]
    for x in (0.0, size[0]):
        area = areas[(face_points[..., 0] == x).all(axis=1)].sum()
        if not np.isclose(area, expected, rtol=1e-6, atol=1e-8):
            raise ValueError("incomplete clamped or loaded end face")
    return points, cells


def evaluate_candidate(problem, shape, h, seed=0, *, mesher=generate_physicsnemo, on_fem=None):
    size = dimensions(problem)
    shape.validate(size)
    points, cells = mesher(problem, shape, h, seed)
    points, cells = validate_volume_mesh(points, cells, size)
    if on_fem is not None:
        on_fem()
    metrics, fields, energy = solve_mesh(problem, points, cells)
    reference = shape.analytic_volume(size)
    measured = metrics["volume_mm3"]
    # Bound mesh approximation error before treating its physical volume as a constraint.
    discrepancy = abs(measured - reference) / np.prod(size)
    if discrepancy > 0.08:
        raise ValueError(
            f"mesh volume {measured:.8g} mm^3 differs from analytic "
            f"{reference:.8g} mm^3 by {discrepancy:.2%} of domain (limit 8%)"
        )
    metrics.update(
        analytic_volume_mm3=reference, volume_discrepancy_fraction=float(discrepancy),
        analytic_fraction=float(reference / np.prod(size)),
        mesh_points=len(points), mesh_tetrahedra=len(cells),
    )
    # Avoid accepting a discretization that undershoots a true over-volume design.
    metrics["feasible"] = bool(metrics["feasible"]
                               and metrics["analytic_fraction"] <= problem.fraction)
    fields["element_energy"] = energy
    return metrics, fields


def run_study(out, shapes, h=0.35, seed=0):
    """Evaluate native 3D implicit candidates; no model weights or GPU."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    size = dimensions(PROBLEM)
    save(out / "config.json", {
        "backend": "physicsnemo.mesh.generate.mesh_implicit_domain",
        "physicsnemo_version": version("nvidia-physicsnemo"),
        "device": "cpu", "mesh_h_mm": h, "seed": seed,
        "domain_mm": size.tolist(), "volume_cap": PROBLEM.fraction,
        "candidates": [{"rx": s.rx, "ry": s.ry} for s in shapes],
    })
    rows = []
    for i, shape in enumerate(shapes):
        folder = out / f"candidate_{i:03d}"
        folder.mkdir()
        row = dict(id=folder.name, rx=shape.rx, ry=shape.ry, feasible=False)
        start = time.monotonic()
        try:
            metrics, fields = evaluate_candidate(PROBLEM, shape, h, seed)
            row.update(metrics)
            np.savez_compressed(folder / "fields.npz", **fields)
        except (ValueError, ArithmeticError, RuntimeError) as exc:
            row["error"] = str(exc)
        row["runtime_seconds"] = time.monotonic() - start
        save(folder / "metrics.json", row)
        rows.append(row)
        save(out / "candidates.json", rows)
    feasible = [row for row in rows if row["feasible"]]
    result = dict(
        best=min(feasible, key=lambda row: row["compliance"])["id"] if feasible else None,
        evaluated=len(rows), feasible=len(feasible), candidates=rows,
    )
    save(out / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--h", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hole", nargs=2, type=float, action="append", metavar=("RX", "RY"),
                        help="Ellipse semiaxes in mm; repeat for more candidates.")
    args = parser.parse_args()
    pairs = args.hole or [(2.9, 1.8), (3.4, 1.7), (3.6, 1.6)]
    try:
        result = run_study(args.out, [EllipticHole(*p) for p in pairs], args.h, args.seed)
    except (ImportError, OSError, ValueError) as exc:
        parser.exit(2, f"Implicit study unavailable: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0 if result["best"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
