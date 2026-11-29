"""CPU-independent checks of the explicit tetrahedral solver and geometry guards."""
import unittest
import numpy as np

from automodsim.fem import evaluate, solve_mesh
from automodsim.implicit import EllipticHole, dimensions, validate_volume_mesh
from automodsim.problems import CASES, mesh


class ImplicitTests(unittest.TestCase):
    def setUp(self):
        self.p = CASES["cantilever_3d"]
        self.size = dimensions(self.p)
        self.points, self.cells, _ = mesh(self.p.domain(), self.p.spacing)

    def test_explicit_mesh_matches_voxel_reference(self):
        pts, cells = validate_volume_mesh(self.points, self.cells, self.size)
        a, old = evaluate(self.p, self.p.domain())
        b, new, _ = solve_mesh(self.p, pts, cells)
        self.assertAlmostEqual(a["compliance"], b["compliance"])
        self.assertAlmostEqual(a["fraction"], b["fraction"])
        np.testing.assert_allclose(old["displacement"], new["displacement"])

    def test_geometry_guards(self):
        invalid = self.cells.copy()
        invalid[0, 0] = len(self.points)
        with self.assertRaisesRegex(ValueError, "index"):
            validate_volume_mesh(self.points, invalid, self.size)
        moved = self.points.copy()
        moved[moved[:, 0] == self.size[0], 0] -= 0.01
        with self.assertRaisesRegex(ValueError, "end face"):
            validate_volume_mesh(moved, self.cells, self.size)
        with self.assertRaises(ValueError):
            EllipticHole(4.9, 1.0).validate(self.size)

    def test_analytic_volume(self):
        hole = EllipticHole(3.0, 1.8)
        hole.validate(self.size)
        self.assertAlmostEqual(hole.analytic_volume(self.size), 200 - 21.6 * np.pi)
        self.assertLess(hole.analytic_volume(self.size) / 200, self.p.fraction)

    def test_real_physicsnemo_optional(self):
        try:
            from physicsnemo.mesh.generate import mesh_implicit_domain
        except ImportError as exc:
            self.skipTest(f"optional implicit mesher unavailable: {exc}")
        from automodsim.implicit import evaluate_candidate
        result, fields = evaluate_candidate(self.p, EllipticHole(3.4, 1.7), 0.35)
        print(
            "PhysicsNeMo candidate volume/compliance:",
            result["volume_mm3"], result["analytic_volume_mm3"], result["compliance"],
        )
        self.assertTrue(result["feasible"])
        self.assertGreater(result["compliance"], 0)
        self.assertEqual(fields["cells"].shape[1], 4)
        np.testing.assert_allclose(result["reactions_N"], [[0, self.p.force, 0]], atol=1e-7)
