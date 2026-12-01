import unittest
import numpy as np
import pytest

pytest.importorskip("skfem")

from toporesearch.cross_solver import (
    solve_skfem_bridge_q1,
    solve_skfem_p1,
    solve_skfem_q1,
)
from toporesearch.fem import evaluate
from toporesearch.problems import (
    CASES,
    MountingBracketProblem,
    SimplySupportedProblem,
)


class CrossSolverTests(unittest.TestCase):
    def test_skfem_p1_matches_internal_fem_on_rectangle_and_bracket(self):
        for case_name in ("cantilever_3d", "multi_load", "bracket_3d"):
            problem = CASES[case_name]
            mask = problem.domain()
            # Carve a non-trivial interior void while preserving connectivity
            mask[2, 1, 1] = False
            internal, _ = evaluate(problem, mask, refinement=1)
            external = solve_skfem_p1(problem, mask, refinement=1)
            with self.subTest(case=case_name):
                self.assertAlmostEqual(
                    external["compliance"], internal["compliance"], places=9
                )
                np.testing.assert_allclose(
                    external["by_load"], internal["by_load"], rtol=1e-9, atol=1e-11
                )
                np.testing.assert_allclose(
                    external["max_displacement_mm"],
                    internal["max_displacement_mm"],
                    rtol=1e-8,
                )
                np.testing.assert_allclose(
                    external["reactions_N"], internal["reactions_N"], atol=1e-7
                )

    def test_skfem_p1_matches_internal_fem_at_refinement_2(self):
        problem = CASES["bracket_3d"]
        mask = problem.domain()
        mask[2, 1, 1] = False
        internal, _ = evaluate(problem, mask, refinement=2)
        external = solve_skfem_p1(problem, mask, refinement=2)
        rel_err = abs(external["compliance"] - internal["compliance"]) / internal["compliance"]
        self.assertLess(rel_err, 1e-9)

    def test_skfem_q1_hex_is_consistent_and_monotone_under_refinement(self):
        problem = CASES["cantilever_3d"]
        mask = problem.domain()
        mask[3:7, 2, 1:3] = False
        q1_r1 = solve_skfem_q1(problem, mask, refinement=1)
        q1_r2 = solve_skfem_q1(problem, mask, refinement=2)
        p1_r2 = solve_skfem_p1(problem, mask, refinement=2)
        # Conforming Q1 refinement should increase compliance (softer)
        self.assertGreater(q1_r2["compliance"], q1_r1["compliance"])
        # Q1 and P1 on the same fine mesh should agree within reasonable discretization spread
        rel_diff = abs(q1_r2["compliance"] - p1_r2["compliance"]) / q1_r2["compliance"]
        self.assertLess(rel_diff, 0.15)
        # Equilibrium: reaction in load axis equals +force
        self.assertAlmostEqual(q1_r1["reactions_N"][0][1], problem.force, places=6)

    def test_skfem_bridge_out_of_family_boundary_condition(self):
        solid = np.ones((12, 5, 3), dtype=bool)
        hollow = solid.copy()
        hollow[3:9, 0:2, :] = False  # arch cutout at bottom middle
        c_solid = solve_skfem_bridge_q1(solid)["compliance"]
        c_hollow = solve_skfem_bridge_q1(hollow)["compliance"]
        self.assertGreater(c_solid, 0.0)
        self.assertGreater(c_hollow, c_solid)

    def test_new_boundary_conditions_match_internal_and_skfem_across_refinement(self):
        problems = [
            SimplySupportedProblem("bridge", (10, 5, 3), fraction=0.65, load_axes=(1,)),
            MountingBracketProblem("mount", (9, 6, 3), fraction=0.70, load_axes=(1, 2)),
        ]
        for problem in problems:
            mask = problem.domain()
            for ref in (1, 2):
                with self.subTest(case=problem.name, refinement=ref):
                    internal, _ = evaluate(problem, mask, refinement=ref)
                    ext_p1 = solve_skfem_p1(problem, mask, refinement=ref)
                    rel_err = abs(ext_p1["compliance"] - internal["compliance"]) / internal["compliance"]
                    self.assertLess(rel_err, 1e-9)
                    np.testing.assert_allclose(ext_p1["by_load"], internal["by_load"], rtol=1e-9)
                    np.testing.assert_allclose(ext_p1["reactions_N"], internal["reactions_N"], atol=1e-7)
            q1_r1 = solve_skfem_q1(problem, mask, refinement=1)
            q1_r2 = solve_skfem_q1(problem, mask, refinement=2)
            p1_r1 = solve_skfem_p1(problem, mask, refinement=1)
            p1_r2 = solve_skfem_p1(problem, mask, refinement=2)
            self.assertAlmostEqual(q1_r1["loaded_area_mm2"], p1_r1["loaded_area_mm2"], places=9)
            self.assertAlmostEqual(q1_r2["loaded_area_mm2"], p1_r2["loaded_area_mm2"], places=9)
            self.assertAlmostEqual(q1_r1["loaded_area_mm2"], q1_r2["loaded_area_mm2"], places=9)
            self.assertGreater(q1_r2["compliance"], q1_r1["compliance"])
            for i, axis in enumerate(problem.load_axes):
                self.assertAlmostEqual(q1_r1["reactions_N"][i][axis], problem.force, places=6)

    def test_offgrid_non_cantilever_geometry_is_rejected_for_area_invariance(self):
        with self.assertRaisesRegex(ValueError, "align"):
            SimplySupportedProblem("odd", (11, 5, 3), fraction=1.0)
        with self.assertRaisesRegex(ValueError, "align"):
            MountingBracketProblem("offgrid", (10, 6, 3), fraction=1.0, load_height=1.6)

    def test_small_spacing_boundary_facet_count_matches_skfem(self):
        from dataclasses import replace
        import skfem
        from toporesearch.cross_solver import _skfem_bc_dofs_and_facets
        from toporesearch.fem import _loaded_face_nodes
        from toporesearch.problems import mesh

        problem = SimplySupportedProblem(
            "tiny_bridge",
            (9, 5, 3),
            spacing=2e-9,
            support_width=2e-9,
            load_half_width=3e-9,
            fraction=0.65,
            load_axes=(1,),
        )
        refinement = 3
        mask = problem.domain()
        solve_mask = mask
        for axis in range(3):
            solve_mask = np.repeat(solve_mask, refinement, axis=axis)
        solve_problem = replace(
            problem,
            shape=tuple(n * refinement for n in problem.shape),
            spacing=problem.spacing / refinement,
        )
        points, cells, _ = mesh(solve_mask, solve_problem.spacing)
        internal_faces = _loaded_face_nodes(solve_problem, points, cells)
        m = skfem.MeshTet(points.T, cells.T)
        basis = skfem.Basis(m, skfem.ElementVector(skfem.ElementTetP1()))
        _, skfem_facets = _skfem_bc_dofs_and_facets(
            problem, m, basis, spacing=solve_problem.spacing
        )
        self.assertEqual(len(internal_faces), len(skfem_facets))
        self.assertEqual(len(internal_faces), 162)

        internal, _ = evaluate(problem, mask, refinement=refinement)
        ext_p1 = solve_skfem_p1(problem, mask, refinement=refinement)
        rel_err = abs(ext_p1["compliance"] - internal["compliance"]) / internal["compliance"]
        self.assertLess(rel_err, 1e-10)

        from toporesearch.cross_solver import solve_skfem_bridge_q1

        bridge_q1 = solve_skfem_bridge_q1(
            np.ones((10, 5, 3), dtype=bool), spacing=2e-9, refinement=refinement
        )
        expected_load_area = 2.0 * 2e-9 * (3 * 2e-9)
        self.assertAlmostEqual(
            bridge_q1["loaded_area_mm2"] / expected_load_area, 1.0, places=9
        )
        bridge_q1_odd = solve_skfem_bridge_q1(mask, spacing=2e-9, refinement=refinement)
        self.assertAlmostEqual(
            bridge_q1_odd["loaded_area_mm2"] / (7.0 / 3.0 * 2e-9 * 3.0 * 2e-9),
            1.0,
            places=9,
        )


if __name__ == "__main__":
    unittest.main()
