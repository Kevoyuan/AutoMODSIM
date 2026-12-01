"""Structured design domains. Distances in mm, forces in N."""

from dataclasses import dataclass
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

    def domain(self):
        domain = np.ones(self.shape, dtype=bool)
        if self.name == "bracket_3d":
            domain[3:, self.shape[1] // 2 :, :] = False
        return domain

    def pads(self):
        pads = self.domain()
        pads[1:-1] = False
        return pads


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
