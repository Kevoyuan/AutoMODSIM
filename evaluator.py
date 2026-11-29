"""Trusted validation, plane-stress FEM, and scoring."""
import numpy as np
from scipy.ndimage import label
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from prepare import SPEC, geometry


def validate(candidate, spec):
    mask = np.asarray(candidate)
    nx, ny = spec["nx"], spec["ny"]
    if (mask.shape != (ny, nx) or mask.dtype.kind not in "biuf"
            or not np.isin(mask, [0, 1]).all()):
        raise ValueError("Expected a binary ny-by-nx mask")
    if mask.sum() != spec["solid_cells"]:
        raise ValueError("Incorrect solid cell count")
    if label(mask)[1] != 1 or not mask[:, 0].any() or not mask[ny//2-1:ny//2+1, -1].all():
        raise ValueError("Solid must be edge-connected and reach the clamp and both load cells")
    return mask


def solve(points, triangles, modulus, poisson, free, loads):
    """Assemble constant-strain triangle stiffnesses and solve each load case."""
    coordinates = points[triangles]
    basis = np.concatenate((np.ones((*triangles.shape, 1)), coordinates), axis=2)
    gradients = np.linalg.inv(basis)[:, 1:, :]
    area = np.abs(np.linalg.det(basis)) / 2
    strain = np.zeros((len(triangles), 3, 6))
    strain[:, 0, ::2] = strain[:, 2, 1::2] = gradients[:, 0]
    strain[:, 1, 1::2] = strain[:, 2, ::2] = gradients[:, 1]
    constitutive = np.array([
        [1, poisson, 0], [poisson, 1, 0], [0, 0, (1-poisson)/2],
    ]) / (1-poisson**2)
    stiffness = (strain.transpose(0, 2, 1) @ constitutive @ strain)
    stiffness *= (area * modulus)[:, None, None]
    dofs = (2 * triangles[:, :, None] + np.arange(2)).reshape(-1, 6)
    matrix = coo_matrix(
        (stiffness.ravel(), (np.repeat(dofs, 6, axis=1).ravel(), np.tile(dofs, (1, 6)).ravel())),
        shape=(2 * len(points), 2 * len(points)),
    ).tocsc()[free][:, free]
    rhs = loads[free]
    displacement = spsolve(matrix, rhs)
    if not np.allclose(matrix @ displacement, rhs, atol=1e-7, rtol=1e-7):
        raise ValueError("FEM residual exceeds tolerance")
    return np.sum(rhs * displacement, axis=0)


def evaluate(candidate, spec=SPEC, mesh=geometry, fem=solve):
    mask = validate(candidate, spec)
    points, triangles, cells = mesh(spec)
    modulus = np.where(mask.ravel()[cells], 1.0, spec["void_modulus"])
    free = np.repeat(points[:, 0] != 0, 2)
    tip, = np.flatnonzero((points[:, 0] == spec["nx"]) & (points[:, 1] == spec["ny"] // 2))
    loads = np.zeros((2 * len(points), 2))
    loads[2 * tip + 1, 0] = -1
    loads[2 * tip, 1] = 1
    compliance = np.asarray(fem(points, triangles, modulus, spec["poisson"], free, loads))
    if compliance.shape != (2,) or not np.isfinite(compliance).all() or (compliance <= 0).any():
        raise ValueError("Invalid compliance")
    return {
        "score": float(compliance.mean()),
        "vertical": float(compliance[0]),
        "horizontal": float(compliance[1]),
        "solid_cells": int(mask.sum()),
    }
