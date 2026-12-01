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
from toporesearch.problems import CASES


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


if __name__ == "__main__":
    unittest.main()
