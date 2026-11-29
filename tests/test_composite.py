"""Validation and real optional integration tests for composable geometry."""
import unittest
from unittest.mock import patch
import tempfile
import time
from pathlib import Path

import numpy as np

from automodsim.composite import Composite, Void, propose_composite
from automodsim.implicit import PROBLEM, dimensions, evaluate_candidate
from automodsim.implicit_research import CASES, episode, source_for


class CompositeTests(unittest.TestCase):
    def setUp(self):
        self.size = dimensions(PROBLEM)
        self.req = dict(step=0, seed=11, size_mm=self.size.tolist(),
                        volume_cap=PROBLEM.fraction, best=None)

    def test_exact_disjoint_volume(self):
        shape = Composite.from_spec(propose_composite(self.req, "double_void"))
        shape.validate(self.size)
        self.assertAlmostEqual(shape.analytic_volume(self.size),
                               200 - 2 * np.pi * 1.8 * 1.6 * 4)
        self.assertEqual(len(shape.voids), 2)
        self.assertEqual(Composite.from_spec(shape.to_spec()), shape)

    def test_ellipsoid_volume_and_walls(self):
        shape = Composite((Void("ellipsoid", (5, 2.5, 2), (2, 1, 1)),))
        shape.validate(self.size)
        self.assertAlmostEqual(shape.analytic_volume(self.size), 200 - 8 * np.pi / 3)
        bad = Composite((Void("ellipsoid", (5, 2.5, 2), (2, 1, 1.9)),))
        with self.assertRaisesRegex(ValueError, "wall"):
            bad.validate(self.size)

    def test_reject_overlap_and_nonfinite(self):
        shape = Composite((Void("ellipse_through_z", (3, 2.5), (1.8, 1.5)),
                           Void("ellipse_through_z", (5, 2.5), (1.8, 1.5))))
        with self.assertRaisesRegex(ValueError, "ligament"):
            shape.validate(self.size)
        with self.assertRaises(ValueError):
            Composite.from_spec({"voids": [{"kind": "ellipsoid",
                "center": [5, 2.5, 2], "radii": [1, float("nan"), 1]}]})

    def test_policy_contract(self):
        for p in CASES.values():
            size = dimensions(p)
            for method in ("single_void", "double_void", "adaptive_double"):
                for step in range(6):
                    req = dict(self.req, step=step, size_mm=size.tolist())
                    shape = Composite.from_spec(propose_composite(req, method))
                    shape.validate(size)
                    self.assertLessEqual(shape.analytic_volume(size) / np.prod(size), p.fraction)

    def test_invalid_proposal_costs_no_physics(self):
        source = "def propose_design(request): return {'voids': []}"
        with tempfile.TemporaryDirectory() as tmp, patch(
                "automodsim.implicit_research.evaluate_candidate") as solver:
            best, trace = episode(PROBLEM, 11, 1, source, Path(tmp) / "episode",
                                  time.monotonic() + 30, 0.35, "composite")
            solver.assert_not_called()
            self.assertIsNone(best)
            self.assertEqual(trace[0]["mesh_calls"], 0)

    def test_real_composite_mesh_optional(self):
        try:
            from physicsnemo.mesh.generate import mesh_implicit_domain
        except ImportError as exc:
            self.skipTest(f"optional PhysicsNeMo unavailable: {exc}")
        import torch
        shape = Composite.from_spec(propose_composite(self.req, "double_void"))
        field = shape.level_set(torch.tensor([[2.5, 2.5, 2.0], [5., 2.5, 2.]], dtype=torch.float64), self.size)
        self.assertGreater(float(field[0]), 0)
        self.assertLess(float(field[1]), 0)
        result, fields = evaluate_candidate(PROBLEM, shape, 0.35)
        print("Composite real FEM:", result["compliance"], result["volume_mm3"],
              result["mesh_tetrahedra"])
        self.assertTrue(result["feasible"])
        self.assertGreater(result["compliance"], 0)
        self.assertEqual(fields["cells"].shape[1], 4)
        np.testing.assert_allclose(result["reactions_N"], [[0, PROBLEM.force, 0]], atol=1e-7)
