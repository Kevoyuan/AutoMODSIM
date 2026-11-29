"""Validated composable implicit geometry for subtractive 3D design.

The proposal is a declarative Boolean union of disjoint void primitives,
subtracted from a fixed rectangular solid. The independent evaluator owns the
field, analytical volume, physical constraints and meshing. No arbitrary
agent-defined field is executed inside the evaluator.
"""
from dataclasses import dataclass
from itertools import combinations

import numpy as np

WALL_MM = 0.5
MAX_VOIDS = 4


def _vector(value, dim, name):
    if (not isinstance(value, (list, tuple)) or len(value) != dim
            or any(type(v) not in (int, float) for v in value)
            or not np.isfinite(value).all()):
        raise ValueError(f"{name} must be {dim} finite numbers in mm")
    return tuple(float(v) for v in value)


@dataclass(frozen=True)
class Void:
    kind: str
    center: tuple
    radii: tuple

    @classmethod
    def from_spec(cls, spec):
        if not isinstance(spec, dict) or set(spec) != {"kind", "center", "radii"}:
            raise ValueError("void requires exactly kind, center and radii")
        kind = spec["kind"]
        if kind not in ("ellipse_through_z", "ellipsoid"):
            raise ValueError("unknown void kind")
        dim = 2 if kind == "ellipse_through_z" else 3
        return cls(kind, _vector(spec["center"], dim, "center"),
                   _vector(spec["radii"], dim, "radii"))

    def bounds(self, size):
        c, r = np.asarray(self.center), np.asarray(self.radii)
        low, high = c - r, c + r
        if self.kind == "ellipse_through_z":
            low, high = np.r_[low, 0.0], np.r_[high, size[2]]
        return low, high

    def volume(self, size):
        if self.kind == "ellipse_through_z":
            return float(np.pi * np.prod(self.radii) * size[2])
        return float(4 * np.pi * np.prod(self.radii) / 3)

    def cut_field(self, x):
        import torch
        dim = len(self.radii)
        c, r = x.new_tensor(self.center), x.new_tensor(self.radii)
        # Positive inside a void; negative outside.
        return (1 - torch.linalg.vector_norm((x[..., :dim] - c) / r, dim=-1)) * min(self.radii)

    def to_spec(self):
        return dict(kind=self.kind, center=list(self.center), radii=list(self.radii))


@dataclass(frozen=True)
class Composite:
    voids: tuple

    @classmethod
    def from_spec(cls, spec):
        if not isinstance(spec, dict) or set(spec) != {"voids"}:
            raise ValueError("composite proposal must contain exactly voids")
        values = spec["voids"]
        if not isinstance(values, list) or not 1 <= len(values) <= MAX_VOIDS:
            raise ValueError("provide between 1 and 4 void primitives")
        return cls(tuple(Void.from_spec(v) for v in values))

    def to_spec(self):
        return {"voids": [v.to_spec() for v in self.voids]}

    def validate(self, size):
        size = np.asarray(size, dtype=float)
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError("expected a positive rectangular 3D domain")
        if not 1 <= len(self.voids) <= MAX_VOIDS:
            raise ValueError("provide between 1 and 4 void primitives")
        boxes = []
        for v in self.voids:
            # Revalidate directly constructed objects as well as parsed specs.
            v = Void.from_spec(v.to_spec())
            if min(v.radii) < WALL_MM:
                raise ValueError("minimum void semiaxis is 0.5 mm")
            low, high = v.bounds(size)
            dim = len(v.radii)
            if np.any(low[:dim] < WALL_MM - 1e-10) or np.any(high[:dim] > size[:dim] - WALL_MM + 1e-10):
                raise ValueError("void violates minimum 0.5 mm outer wall or end pad")
            boxes.append((low, high))
        for (lo1, hi1), (lo2, hi2) in combinations(boxes, 2):
            # Conservative axis-aligned separation: guarantee disjoint voids
            # and at least 0.5 mm ligament along one coordinate.
            if not np.any(np.maximum(lo2 - hi1, lo1 - hi2) >= WALL_MM - 1e-10):
                raise ValueError("void bounds overlap or violate 0.5 mm ligament")
        if self.analytic_volume(size) <= 0:
            raise ValueError("nonpositive material volume")

    def analytic_volume(self, size):
        # Exact subtraction because validated void bounding boxes are disjoint.
        return float(np.prod(size) - sum(v.volume(size) for v in self.voids))

    def level_set(self, x, size):
        import torch
        # Domain bounds supplied by the mesher; subtract the union of voids.
        return torch.stack([v.cut_field(x) for v in self.voids], dim=-1).amax(dim=-1)


COMPOSITE_METHODS = {
    "single_void": "Use a centered through-ellipse as a one-void reference.",
    "double_void": "Split removed material into two separated holes, preserving a central ligament.",
    "adaptive_double": "Refine two-hole proportions using the best physically evaluated geometry.",
}

COMPOSITE_PROGRAM = """# Composable implicit 3D research
Minimize normalized compliance under the fixed 75% volume cap. Edit only
design.py and hypothesis.md. Implement propose_design(request) returning
{"voids": [{"kind": "ellipse_through_z", "center": [x,y], "radii": [rx,ry]}]}
or an ellipsoid with three coordinates and radii. One to four voids may be
combined. Coordinates are physical millimeters. All semiaxes are >= 0.5 mm;
maintain at least 0.5 mm material at outer walls and loaded/clamped ends
(through-z voids intentionally open on z faces). For every pair, their
axis-aligned bounding boxes must be separated by 0.5 mm on at least one axis.
The fixed evaluator subtracts their union from the rectangular domain and
computes exact removed volume, meshes it, validates geometry and runs FEM.
Request fields: step, seed, size_mm, volume_cap, best and trials. Best/trial
records include proposal voids and actual physical metrics or errors. Read
history.json and evidence.json; write an evidence-based hypothesis, then a
new search algorithm. Do not execute private FEM, alter constraints, read
held-out results or fabricate evidence. Trusted local execution only.
"""


def propose_composite(request, method):
    """Fixed single/multiple-hole baselines; external editors may replace them."""
    length, height, depth = request["size_mm"]
    step = request["step"]
    if method == "single_void":
        x = [0.34, 0.36, 0.31][step % 3]
        y = 0.34
        voids = [Void("ellipse_through_z", (length / 2, height / 2),
                      (x * length, y * height))]
    elif method in ("double_void", "adaptive_double"):
        x = [0.18, 0.19, 0.17][step % 3]
        y = 0.32
        best = request.get("best")
        if method == "adaptive_double" and step and best:
            previous = best["voids"][0]["radii"][0] / length
            x = float(np.clip(previous + (0.008 if step % 2 else -0.008), 0.16, 0.19))
        voids = [Void("ellipse_through_z", (center * length, height / 2),
                      (x * length, y * height)) for center in (0.25, 0.75)]
    else:
        raise ValueError("unknown composite strategy")
    return Composite(tuple(voids)).to_spec()
