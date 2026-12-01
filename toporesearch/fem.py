"""P1 simplex elasticity with eliminated void, exact element stiffness and face tractions."""

from dataclasses import replace
from itertools import combinations
from math import factorial
import warnings
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import MatrixRankWarning, spsolve
from .problems import Problem, mesh, validate


def operators(points, cells, young, nu):
    dim = points.shape[1]
    if not (young > 0 and -1 < nu < 0.5):
        raise ValueError("invalid isotropic material")
    basis = np.concatenate((np.ones((*cells.shape, 1)), points[cells]), axis=2)
    volume = abs(np.linalg.det(basis)) / factorial(dim)
    if not np.all(volume > 0):
        raise ValueError("degenerate simplex")
    gradients = np.linalg.inv(basis)[:, 1:, :]
    shear = list(combinations(range(dim), 2))
    n = dim + len(shear)
    B = np.zeros((len(cells), n, dim * (dim + 1)))
    for axis in range(dim):
        B[:, axis, axis::dim] = gradients[:, axis]
    for row, (i, j) in enumerate(shear, dim):
        B[:, row, i::dim] = gradients[:, j]
        B[:, row, j::dim] = gradients[:, i]
    mu = young / (2 * (1 + nu))
    lam = young * nu / (1 - nu**2) if dim == 2 else 2 * mu * nu / (1 - 2 * nu)
    D = np.eye(n) * mu
    D[:dim, :dim] = lam + 2 * mu * np.eye(dim)
    return B, D, volume


def traction(points, cells, force, axis):
    dim = points.shape[1]
    rhs = np.zeros_like(points)
    end = points[:, 0] == points[:, 0].max()
    for face in combinations(range(dim + 1), dim):
        nodes = cells[:, face]
        nodes = nodes[end[nodes].all(axis=1)]
        edge = points[nodes[:, 1]] - points[nodes[:, 0]]
        measure = np.linalg.norm(edge, axis=1)
        if dim == 3:
            measure = (
                np.linalg.norm(
                    np.cross(edge, points[nodes[:, 2]] - points[nodes[:, 0]]), axis=1
                )
                / 2
            )
        np.add.at(rhs[:, axis], nodes, measure[:, None] / dim)
    area = rhs.sum()
    if area <= 0:
        raise ValueError("missing loaded face")
    return (rhs * force / area).ravel()


def evaluate(problem: Problem, candidate, *, refinement: int = 1) -> tuple:
    if type(refinement) is not int or not 1 <= refinement <= 3:
        raise ValueError("refinement must be 1, 2, or 3")
    return evaluate_frozen_geometry(problem, candidate, refinement=refinement)


def evaluate_frozen_geometry(problem, candidate, *, refinement=1, mesh_fields=False):
    """Validate the design on its original grid, then solve its refined mesh."""
    if type(refinement) is not int or refinement < 1:
        raise ValueError("refinement must be a positive integer")
    mask = validate(problem, candidate)
    fraction = mask.sum() / problem.domain().sum()
    if refinement > 1:
        solve_mask = mask
        for axis in range(mask.ndim):
            solve_mask = np.repeat(solve_mask, refinement, axis=axis)
        solve_problem = replace(
            problem,
            shape=tuple(n * refinement for n in problem.shape),
            spacing=problem.spacing / refinement,
        )
    else:
        solve_mask, solve_problem = mask, problem
    points, cells, owners = mesh(solve_mask, solve_problem.spacing)
    metrics, fields, energy = solve_mesh(
        solve_problem, points, cells, fraction=fraction
    )
    metrics["refinement"] = refinement
    fine_energy = np.bincount(
        owners, weights=energy.mean(axis=1), minlength=solve_mask.size
    ).reshape(solve_mask.shape)
    if mesh_fields:
        mask, cell_energy = solve_mask, fine_energy
    elif refinement > 1:
        split_shape = tuple(v for n in mask.shape for v in (n, refinement))
        cell_energy = fine_energy.reshape(split_shape).sum(
            axis=tuple(range(1, 2 * mask.ndim, 2))
        )
    else:
        cell_energy = fine_energy
    fields.update(owners=owners, mask=mask, cell_energy=cell_energy)
    return metrics, fields


def solve_mesh(problem: Problem, points, cells, *, fraction=None):
    """Solve an explicitly meshed geometry using the same elasticity formulation.

    Caller must validate topology and physical support/load regions. The supplied
    coordinates must lie in the problem frame with exact x=0 and x=L end faces.
    """
    dim = points.shape[1]
    B, D, volumes = operators(points, cells, problem.young, problem.poisson)
    dofs = (cells[:, :, None] * dim + np.arange(dim)).reshape(len(cells), -1)
    ke = (B.transpose(0, 2, 1) @ D @ B) * volumes[:, None, None]
    width = dofs.shape[1]
    K = coo_matrix(
        (
            ke.ravel(),
            (np.repeat(dofs, width, axis=1).ravel(), np.tile(dofs, (1, width)).ravel()),
        ),
        shape=(points.size, points.size),
    ).tocsc()
    axes = list(problem.load_axes)
    F = np.column_stack(
        [traction(points, cells, -problem.force, axis) for axis in axes]
    )
    free = np.repeat(points[:, 0] != 0, dim)
    U = np.zeros_like(F)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MatrixRankWarning)
        try:
            U[free] = spsolve(K[free][:, free], F[free]).reshape(-1, len(axes))
        except MatrixRankWarning as exc:
            raise ArithmeticError("singular stiffness matrix") from exc
    reaction = K @ U - F
    if not np.isfinite(U).all() or np.max(abs(reaction[free])) > 1e-7:
        raise ArithmeticError("elasticity equilibrium failed")
    strain = B @ U[dofs]
    stress = D @ strain
    normal = list(stress[:, :dim].transpose(1, 0, 2))
    if dim == 2:
        normal.append(np.zeros_like(normal[0]))
    a, b, c = normal
    vm = np.sqrt(
        ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2) / 2
        + 3 * (stress[:, dim:] ** 2).sum(axis=1)
    )
    energy = (strain * stress).sum(axis=1) * volumes[:, None] / 2
    compliance = (U * F).sum(axis=0)
    displacement = U.reshape(len(points), dim, -1)
    if fraction is None:
        fraction = volumes.sum() / (problem.domain().sum() * problem.spacing**dim)
    metrics = dict(
        compliance=float(compliance.mean()),
        by_load=compliance.tolist(),
        volume_mm3=float(volumes.sum()),
        mass_kg=float(volumes.sum() * problem.density),
        fraction=float(fraction),
        feasible=bool(fraction <= problem.fraction + 1e-12),
        max_displacement_mm=float(np.linalg.norm(displacement, axis=1).max()),
        stress_p95_mpa=float(np.percentile(vm, 95, axis=0).max()),
        strain_energy_Nmm=energy.sum(axis=0).tolist(),
        reactions_N=reaction.reshape(len(points), dim, -1)[points[:, 0] == 0]
        .sum(axis=0)
        .T.tolist(),
    )
    fields = dict(
        points=points,
        cells=cells,
        displacement=displacement,
        strain=strain,
        stress=stress,
        von_mises=vm,
    )
    return metrics, fields, energy
