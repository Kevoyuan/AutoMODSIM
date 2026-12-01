"""Structured design domains. Distances in mm, forces in N."""

from dataclasses import asdict, dataclass
from itertools import permutations
import numpy as np
from scipy.ndimage import label


@dataclass(frozen=True)
class Problem:
    name: str
    shape: tuple
    spacing: float = 1.0
    young: float = 70000.0
    poisson: float = 0.30
    density: float = 2.7e-6  # kg/mm^3
    force: float = 10.0
    fraction: float = 0.75
    load_axes: tuple = (1,)

    def __post_init__(self):
        axes = tuple(int(a) for a in self.load_axes)
        if self.name.startswith("multi_load") and axes == (1,):
            axes = (1, 2)
        if not axes or any(a < 1 or a >= len(self.shape) for a in axes):
            raise ValueError("invalid load_axes for problem dimension")
        object.__setattr__(self, "load_axes", axes)

    @property
    def bc_type(self) -> str:
        return "cantilever"

    def domain(self):
        domain = np.ones(self.shape, dtype=bool)
        if self.name == "bracket_3d":
            domain[3:, self.shape[1] // 2 :, :] = False
        return domain

    def pads(self):
        pads = self.domain()
        pads[1:-1] = False
        return pads


@dataclass(frozen=True)
class HoledCantileverProblem(Problem):
    """Cantilever domain with an internal rectangular through-hole."""

    hole_x: tuple = (3.0, 8.0)
    hole_y: tuple = (2.0, 4.0)

    def __post_init__(self):
        super().__post_init__()
        if len(self.shape) != 3:
            raise ValueError("HoledCantileverProblem requires a 3D shape")
        object.__setattr__(self, "hole_x", (float(self.hole_x[0]), float(self.hole_x[1])))
        object.__setattr__(self, "hole_y", (float(self.hole_y[0]), float(self.hole_y[1])))

    def domain(self):
        domain = np.ones(self.shape, dtype=bool)
        xc = (np.arange(self.shape[0]) + 0.5) * self.spacing
        yc = (np.arange(self.shape[1]) + 0.5) * self.spacing
        in_x = (xc > self.hole_x[0]) & (xc < self.hole_x[1])
        in_y = (yc > self.hole_y[0]) & (yc < self.hole_y[1])
        domain[np.ix_(in_x, in_y, np.ones(self.shape[2], dtype=bool))] = False
        return domain


def _is_grid_aligned(value: float, spacing: float) -> bool:
    ratio = value / spacing
    return abs(ratio - round(ratio)) <= 1e-9


@dataclass(frozen=True)
class SimplySupportedProblem(Problem):
    """3D simply supported bridge/MBB beam: pinned left bottom, roller right bottom, top-center load."""

    support_width: float = 1.0
    load_half_width: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if len(self.shape) != 3:
            raise ValueError("SimplySupportedProblem requires a 3D shape")
        if self.support_width <= 0 or self.load_half_width <= 0:
            raise ValueError("support_width and load_half_width must be positive")
        L = self.shape[0] * self.spacing
        if not (
            _is_grid_aligned(self.support_width, self.spacing)
            and _is_grid_aligned(L / 2.0 - self.load_half_width, self.spacing)
            and _is_grid_aligned(2.0 * self.load_half_width, self.spacing)
        ):
            raise ValueError(
                "SimplySupportedProblem support_width and load patch must align with coarse voxel boundaries"
            )

    @property
    def bc_type(self) -> str:
        return "simply_supported"

    def domain(self):
        return np.ones(self.shape, dtype=bool)

    def pads(self):
        nx, ny, _ = self.shape
        h = self.spacing
        L = nx * h
        tol = min(1e-9, 1e-5 * h)
        pads = np.zeros(self.shape, dtype=bool)
        x_lo = np.arange(nx) * h
        x_hi = (np.arange(nx) + 1) * h
        left = x_lo < self.support_width - tol
        right = x_hi > L - self.support_width + tol
        center = (x_hi > L / 2.0 - self.load_half_width + tol) & (
            x_lo < L / 2.0 + self.load_half_width - tol
        )
        pads[left, 0, :] = True
        pads[right, 0, :] = True
        pads[center, ny - 1, :] = True
        return pads


@dataclass(frozen=True)
class MountingBracketProblem(Problem):
    """3D dual-ear engineering mounting bracket with lower eccentric right load."""

    ear_height: float = 2.0
    load_height: float = 2.0
    cutout_x: float = 4.0
    cutout_y: float = 4.0

    def __post_init__(self):
        super().__post_init__()
        if len(self.shape) != 3:
            raise ValueError("MountingBracketProblem requires a 3D shape")
        if min(self.ear_height, self.load_height, self.cutout_x, self.cutout_y) <= 0:
            raise ValueError("bracket geometric dimensions must be positive")
        if not all(
            _is_grid_aligned(val, self.spacing)
            for val in (self.ear_height, self.load_height, self.cutout_x, self.cutout_y)
        ):
            raise ValueError(
                "MountingBracketProblem geometric dimensions must align with coarse voxel boundaries"
            )

    @property
    def bc_type(self) -> str:
        return "mounting_bracket"

    def domain(self):
        nx, ny, _ = self.shape
        h = self.spacing
        xc = (np.arange(nx) + 0.5) * h
        yc = (np.arange(ny) + 0.5) * h
        domain = np.ones(self.shape, dtype=bool)
        cut_x = xc > self.cutout_x
        cut_y = yc > self.cutout_y
        domain[np.ix_(cut_x, cut_y, np.ones(self.shape[2], dtype=bool))] = False
        return domain

    def pads(self):
        nx, ny, _ = self.shape
        h = self.spacing
        H = ny * h
        tol = min(1e-9, 1e-5 * h)
        y_lo = np.arange(ny) * h
        y_hi = (np.arange(ny) + 1) * h
        left_ears = (y_lo < self.ear_height - tol) | (y_hi > H - self.ear_height + tol)
        right_load = y_lo < self.load_height - tol
        pads = np.zeros(self.shape, dtype=bool)
        pads[0, left_ears, :] = True
        pads[nx - 1, right_load, :] = True
        return pads & self.domain()


def serialize_problem(problem: Problem) -> dict:
    """Serialize a Problem or subclass with its boundary condition type and class name."""
    return {
        **asdict(problem),
        "bc_type": problem.bc_type,
        "problem_class": type(problem).__name__,
    }


CASES = {
    case.name: case
    for case in (
        Problem("cantilever_2d", (16, 6), load_axes=(1,)),
        Problem("cantilever_3d", (10, 5, 4), load_axes=(1,)),
        Problem("multi_load_dev", (8, 5, 4), load_axes=(1, 2)),
        Problem("bracket_3d", (9, 6, 4), load_axes=(1,)),
        Problem("multi_load", (10, 5, 4), load_axes=(1, 2)),
    )
}
DEV = ("cantilever_2d", "cantilever_3d", "multi_load_dev")
SEEDS = (11, 29)


def validate(problem, candidate):
    mask = np.asarray(candidate)
    if mask.shape != problem.shape or not np.isin(mask, [0, 1]).all():
        raise ValueError("expected one binary value per design cell")
    mask = mask.astype(bool)
    if (mask & ~problem.domain()).any() or not mask[problem.pads()].all():
        raise ValueError("domain or pad violation")
    if label(mask)[1] != 1:
        raise ValueError("disconnected solid")
    return mask


def mesh(mask, h):
    """Conforming Freudenthal triangulation of occupied pixels/voxels."""
    if not (np.isfinite(h) and h > 0):
        raise ValueError("invalid mesh spacing")
    origins = np.argwhere(mask)
    dim = mask.ndim
    pieces = []
    for axes in permutations(range(dim)):
        offsets = np.vstack(
            (np.zeros(dim, int), np.eye(dim, dtype=int)[list(axes)].cumsum(axis=0))
        )
        pieces.append(origins[:, None, :] + offsets)
    vertices = np.concatenate(pieces)
    points, indices = np.unique(vertices.reshape(-1, dim), axis=0, return_inverse=True)
    elements = indices.reshape(vertices.shape[:2])
    return points * h, elements, np.tile(np.flatnonzero(mask), len(pieces))
