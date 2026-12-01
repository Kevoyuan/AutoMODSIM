"""Independent third-party FEM cross-solver verification using scikit-fem.

Verifies frozen binary designs from TopoResearch without sharing any stiffness
assembly, traction integration, or boundary-condition code with toporesearch.fem:
  1. P1 tetrahedral verification (skfem.MeshTet + ElementTetP1): checks that
     toporesearch.fem agrees with an independent FEM library to machine precision.
  2. Q1 hexahedral verification (skfem.MeshHex + ElementHex1): uses a completely
     different element family (trilinear 8-node hexahedra, no simplex bias) to
     test whether relative rankings across strategies are solver-independent.
  3. Out-of-family boundary conditions (e.g., simply supported bridge / MBB beam)
     solved independently for generalization studies.
"""

from typing import Dict, Optional, Sequence, Tuple
import numpy as np

from .problems import Problem, mesh, validate


def _require_skfem():
    try:
        import skfem
        from skfem import Basis, FacetBasis, MeshHex, MeshTet, solve, enforce
        from skfem.helpers import ddot, sym_grad, trace
        from skfem.models.elasticity import lame_parameters, linear_elasticity
        return (
            skfem, Basis, FacetBasis, MeshHex, MeshTet, solve, enforce,
            ddot, sym_grad, trace, lame_parameters, linear_elasticity,
        )
    except ImportError as exc:
        raise ImportError(
            "scikit-fem is required for independent cross-solver verification; "
            "install with `pip install scikit-fem`."
        ) from exc


def _build_hex_mesh(mask: np.ndarray, spacing: float):
    """Build a 3D hexahedral mesh directly from occupied voxel coordinates."""
    if mask.ndim != 3:
        raise ValueError("Q1 hexahedral verification requires a 3D binary mask")
    occ = np.argwhere(mask)
    if len(occ) == 0:
        raise ValueError("empty mask")
    # skfem MeshHex vertex ordering (matching VTK/skfem reference hex):
    # (0,0,0), (1,0,0), (0,1,0), (0,0,1), (1,1,0), (1,0,1), (0,1,1), (1,1,1)
    offsets = np.array([
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1],
        [1, 1, 1],
    ], dtype=int)
    grid_shape = tuple(n + 1 for n in mask.shape)
    corners = occ[:, None, :] + offsets[None, :, :]
    flat = np.ravel_multi_index(
        (corners[..., 0], corners[..., 1], corners[..., 2]), grid_shape
    )
    used, inv = np.unique(flat, return_inverse=True)
    coords = np.column_stack(np.unravel_index(used, grid_shape)).astype(float) * spacing
    elements = inv.reshape(len(occ), 8)
    return coords, elements


def solve_skfem_p1(
    problem: Problem,
    candidate,
    *,
    refinement: int = 1,
    validate_mask: bool = True,
) -> Dict:
    """Independently solve a frozen 3D binary mask with scikit-fem P1 tetrahedra."""
    (
        skfem, Basis, FacetBasis, _, MeshTet, solve, enforce,
        _, _, _, lame_parameters, linear_elasticity,
    ) = _require_skfem()

    mask = validate(problem, candidate) if validate_mask else np.asarray(candidate, dtype=bool)
    if mask.ndim != 3:
        raise ValueError("solve_skfem_p1 currently supports 3D problems")
    if refinement > 1:
        solve_mask = mask
        for axis in range(3):
            solve_mask = np.repeat(solve_mask, refinement, axis=axis)
        spacing = problem.spacing / refinement
    else:
        solve_mask = mask
        spacing = problem.spacing

    points, cells, _ = mesh(solve_mask, spacing)
    m = MeshTet(points.T, cells.T)
    e = skfem.ElementVector(skfem.ElementTetP1())
    basis = Basis(m, e)

    lam, mu = lame_parameters(problem.young, problem.poisson)
    K = linear_elasticity(lam, mu).assemble(basis)

    x_min = float(points[:, 0].min())
    x_max = float(points[:, 0].max())
    fixed_facets = m.facets_satisfying(lambda x: np.isclose(x[0], x_min, atol=1e-9))
    loaded_facets = m.facets_satisfying(lambda x: np.isclose(x[0], x_max, atol=1e-9))
    if len(loaded_facets) == 0:
        raise ValueError("missing loaded face in skfem P1 mesh")

    D = basis.get_dofs(fixed_facets).all()
    fbasis = FacetBasis(m, e, facets=loaded_facets)

    # Compute exact loaded face area via facet integration of 1.0
    @skfem.Functional
    def area_form(w):
        return 1.0

    loaded_area = float(area_form.assemble(fbasis))
    if loaded_area <= 0:
        raise ValueError("non-positive loaded face area")

    by_load = []
    max_disp = 0.0
    reactions = []
    for axis in problem.load_axes:
        t_vec = np.zeros(3, dtype=float)
        t_vec[axis] = -problem.force / loaded_area

        @skfem.LinearForm
        def load_form(v, w):
            return t_vec[0] * v[0] + t_vec[1] * v[1] + t_vec[2] * v[2]

        f = load_form.assemble(fbasis)
        u = solve(*enforce(K, f, D=D))
        comp = float(u @ f)
        by_load.append(comp)
        u_nodal = u.reshape(-1, 3)
        max_disp = max(max_disp, float(np.linalg.norm(u_nodal, axis=1).max()))
        r = K @ u - f
        r_nodal = r.reshape(-1, 3)
        fixed_nodes = np.isclose(m.p[0], x_min, atol=1e-9)
        reactions.append(r_nodal[fixed_nodes].sum(axis=0).tolist())

    return dict(
        solver="skfem_p1_tet",
        skfem_version=skfem.__version__,
        refinement=refinement,
        compliance=float(np.mean(by_load)),
        by_load=by_load,
        max_displacement_mm=max_disp,
        reactions_N=reactions,
        n_nodes=int(m.p.shape[1]),
        n_elements=int(m.t.shape[1]),
        loaded_area_mm2=loaded_area,
    )


def solve_skfem_q1(
    problem: Problem,
    candidate,
    *,
    refinement: int = 1,
    validate_mask: bool = True,
) -> Dict:
    """Independently solve a frozen 3D binary mask with scikit-fem Q1 hexahedra.

    Uses trilinear 8-node hexahedral elements directly on the voxel grid,
    eliminating any tetrahedral subdivision orientation bias.
    """
    (
        skfem, Basis, FacetBasis, MeshHex, _, solve, enforce,
        _, _, _, lame_parameters, linear_elasticity,
    ) = _require_skfem()

    mask = validate(problem, candidate) if validate_mask else np.asarray(candidate, dtype=bool)
    if mask.ndim != 3:
        raise ValueError("solve_skfem_q1 requires a 3D problem")
    if refinement > 1:
        solve_mask = mask
        for axis in range(3):
            solve_mask = np.repeat(solve_mask, refinement, axis=axis)
        spacing = problem.spacing / refinement
    else:
        solve_mask = mask
        spacing = problem.spacing

    coords, elements = _build_hex_mesh(solve_mask, spacing)
    m = MeshHex(coords.T, elements.T)
    e = skfem.ElementVector(skfem.ElementHex1())
    basis = Basis(m, e)

    lam, mu = lame_parameters(problem.young, problem.poisson)
    K = linear_elasticity(lam, mu).assemble(basis)

    x_min = float(coords[:, 0].min())
    x_max = float(coords[:, 0].max())
    fixed_facets = m.facets_satisfying(lambda x: np.isclose(x[0], x_min, atol=1e-9))
    loaded_facets = m.facets_satisfying(lambda x: np.isclose(x[0], x_max, atol=1e-9))
    if len(loaded_facets) == 0:
        raise ValueError("missing loaded face in skfem Q1 mesh")

    D = basis.get_dofs(fixed_facets).all()
    fbasis = FacetBasis(m, e, facets=loaded_facets)

    @skfem.Functional
    def area_form(w):
        return 1.0

    loaded_area = float(area_form.assemble(fbasis))

    by_load = []
    max_disp = 0.0
    reactions = []
    for axis in problem.load_axes:
        t_vec = np.zeros(3, dtype=float)
        t_vec[axis] = -problem.force / loaded_area

        @skfem.LinearForm
        def load_form(v, w):
            return t_vec[0] * v[0] + t_vec[1] * v[1] + t_vec[2] * v[2]

        f = load_form.assemble(fbasis)
        u = solve(*enforce(K, f, D=D))
        comp = float(u @ f)
        by_load.append(comp)
        u_nodal = u.reshape(-1, 3)
        max_disp = max(max_disp, float(np.linalg.norm(u_nodal, axis=1).max()))
        r = K @ u - f
        r_nodal = r.reshape(-1, 3)
        fixed_nodes = np.isclose(m.p[0], x_min, atol=1e-9)
        reactions.append(r_nodal[fixed_nodes].sum(axis=0).tolist())

    return dict(
        solver="skfem_q1_hex",
        skfem_version=skfem.__version__,
        refinement=refinement,
        compliance=float(np.mean(by_load)),
        by_load=by_load,
        max_displacement_mm=max_disp,
        reactions_N=reactions,
        n_nodes=int(m.p.shape[1]),
        n_elements=int(m.t.shape[1]),
        loaded_area_mm2=loaded_area,
    )


def solve_skfem_bridge_q1(
    mask: np.ndarray,
    *,
    spacing: float = 1.0,
    young: float = 70000.0,
    poisson: float = 0.30,
    force: float = 10.0,
    refinement: int = 1,
) -> Dict:
    """Out-of-family boundary condition: two-end bottom-supported bridge with top-center load.

    Left bottom strip (x <= spacing, y == 0) is pinned (u_x = u_y = u_z = 0);
    right bottom strip (x >= L - spacing, y == 0) is roller-supported (u_y = 0);
    a downward force (-y) is applied on the top-center strip.
    """
    (
        skfem, Basis, FacetBasis, MeshHex, _, solve, enforce,
        _, _, _, lame_parameters, linear_elasticity,
    ) = _require_skfem()

    mask = np.asarray(mask, dtype=bool)
    if refinement > 1:
        solve_mask = mask
        for axis in range(3):
            solve_mask = np.repeat(solve_mask, refinement, axis=axis)
        h = spacing / refinement
    else:
        solve_mask = mask
        h = spacing

    coords, elements = _build_hex_mesh(solve_mask, h)
    m = MeshHex(coords.T, elements.T)
    e = skfem.ElementVector(skfem.ElementHex1())
    basis = Basis(m, e)

    lam, mu = lame_parameters(young, poisson)
    K = linear_elasticity(lam, mu).assemble(basis)

    L = mask.shape[0] * spacing
    H = mask.shape[1] * spacing
    left_support = m.facets_satisfying(
        lambda x: np.isclose(x[1], 0.0, atol=1e-9) & (x[0] <= spacing + 1e-9)
    )
    right_support = m.facets_satisfying(
        lambda x: np.isclose(x[1], 0.0, atol=1e-9) & (x[0] >= L - spacing - 1e-9)
    )
    center_lo = (L / 2.0) - spacing
    center_hi = (L / 2.0) + spacing
    load_facets = m.facets_satisfying(
        lambda x: np.isclose(x[1], H, atol=1e-9)
        & (x[0] >= center_lo - 1e-9)
        & (x[0] <= center_hi + 1e-9)
    )
    if len(left_support) == 0 or len(right_support) == 0 or len(load_facets) == 0:
        raise ValueError("missing bridge support or load facets")

    d_left = basis.get_dofs(left_support).all()
    d_right = basis.get_dofs(right_support).nodal["u^2"]
    D = np.union1d(d_left, d_right)

    fbasis = FacetBasis(m, e, facets=load_facets)

    @skfem.Functional
    def area_form(w):
        return 1.0

    loaded_area = float(area_form.assemble(fbasis))

    @skfem.LinearForm
    def load_form(v, w):
        return (-force / loaded_area) * v[1]

    f = load_form.assemble(fbasis)
    u = solve(*enforce(K, f, D=D))
    comp = float(u @ f)
    u_nodal = u.reshape(-1, 3)
    return dict(
        solver="skfem_q1_hex_bridge",
        skfem_version=skfem.__version__,
        refinement=refinement,
        compliance=comp,
        max_displacement_mm=float(np.linalg.norm(u_nodal, axis=1).max()),
        n_nodes=int(m.p.shape[1]),
        n_elements=int(m.t.shape[1]),
        loaded_area_mm2=loaded_area,
    )
