import unittest
from dataclasses import replace
from unittest.mock import patch
import numpy as np

from automodsim.density import project_density
from automodsim.fem import evaluate, traction
from automodsim.problems import CASES
from automodsim.strategies import next_candidate


class AdapterTests(unittest.TestCase):
    def test_density_projection(self):
        p = CASES["cantilever_2d"]
        req = dict(
            domain=p.domain(), pads=p.pads(), target=72, step=0, seed=11, best=None
        )
        field = np.asarray(next_candidate(req, "procedural")["mask"], float)
        np.testing.assert_array_equal(project_density(p, field), field)
        with self.assertRaises(ValueError):
            project_density(p, np.full(p.shape, np.nan))

    def test_axial_bar(self):
        p = replace(CASES["cantilever_3d"], poisson=0.0)
        with patch(
            "automodsim.fem.traction",
            side_effect=lambda x, t, f, axis: traction(x, t, f, 0),
        ):
            metrics, fields = evaluate(p, p.domain())
        length, height, width = np.array(p.shape) * p.spacing
        expected = p.force * length / (height * width * p.young)
        self.assertAlmostEqual(metrics["max_displacement_mm"], expected, places=12)
        self.assertAlmostEqual(metrics["compliance"], p.force * expected, places=12)
