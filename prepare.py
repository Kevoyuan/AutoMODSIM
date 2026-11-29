"""Public benchmark specification and structured geometry backend."""
import json

import numpy as np

SPEC = {
    "name": "cantilever-v1",
    "nx": 32,
    "ny": 12,
    "solid_cells": 192,
    "poisson": 0.3,
    "void_modulus": 1e-3,
    "seed": 42,
}


def geometry(spec):
    """Return points, triangles, and each triangle's design cell index."""
    nx, ny = spec["nx"], spec["ny"]
    x, y = np.meshgrid(np.arange(nx + 1), np.arange(ny + 1))
    points = np.column_stack((x.ravel(), y.ravel()))
    corners = np.arange((nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1)
    a, b = corners[:-1, :-1].ravel(), corners[:-1, 1:].ravel()
    c, d = corners[1:, :-1].ravel(), corners[1:, 1:].ravel()
    triangles = np.vstack((np.column_stack((a, b, d)), np.column_stack((a, d, c))))
    return points, triangles, np.tile(np.arange(nx * ny), 2)


if __name__ == "__main__":
    print(json.dumps(SPEC, indent=2))
