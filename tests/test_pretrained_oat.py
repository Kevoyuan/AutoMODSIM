"""CPU tests for the model-independent adapter; no fake neural inference."""
from dataclasses import replace
import tempfile
from pathlib import Path
import unittest

import numpy as np

from automodsim.pretrained_oat import (
    CASE_2D, CASE_3D, align_density, condition_spec, connected_projection, score_density,
)


class PretrainedBridgeTests(unittest.TestCase):
    def test_condition_alignment_and_force(self):
        spec = condition_spec(CASE_2D, 4)
        self.assertEqual((spec["width"], spec["height"]), (64, 24))
        self.assertEqual(spec["aspect"], [1, 0.375])
        self.assertTrue(np.all(np.asarray(spec["support"])[:, 0] == 0))
        self.assertTrue(np.all(np.asarray(spec["loads"])[:, 0] == 1))
        self.assertAlmostEqual(np.asarray(spec["loads"])[:, 3].sum(), -1)

    def test_renderer_axis_mapping(self):
        density = np.arange(96).reshape(6, 16)
        raw = np.repeat(np.repeat(density, 4, axis=0), 4, axis=1)
        np.testing.assert_array_equal(align_density(raw, CASE_2D, 4), density.T)
        with self.assertRaises(ValueError):
            align_density(raw.T, CASE_2D, 4)

    def test_projection_connected_and_bounded(self):
        density = np.random.default_rng(42).random(CASE_2D.shape)
        a = connected_projection(CASE_2D, density)
        b = connected_projection(CASE_2D, density)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.sum(), int(np.prod(CASE_2D.shape) * CASE_2D.fraction))
        self.assertTrue(a[CASE_2D.pads()].all())
        with self.assertRaises(ValueError):
            connected_projection(CASE_2D, density * np.nan)

    def test_tight_volume_detour_falls_back_to_feasible_row(self):
        p = replace(CASE_2D, shape=(5, 3), fraction=0.6)
        density = np.zeros(p.shape)
        density[p.pads()] = 1
        for xy in ((1, 0), (2, 0), (2, 1), (3, 1)):
            density[xy] = 1
        mask = connected_projection(p, density)
        self.assertEqual(int(mask.sum()), 9)
        self.assertTrue(mask[p.pads()].all())
        self.assertTrue(mask[1:-1, 0].all())
        np.testing.assert_array_equal(mask, connected_projection(p, density))
        with self.assertRaisesRegex(ValueError, "volume budget"):
            connected_projection(replace(p, fraction=8/15), density)

    def test_projection_at_minimum_for_random_rectangles(self):
        rng = np.random.default_rng(42)
        for nx, ny in ((3, 2), (5, 3), (8, 4), (12, 6)):
            target = 2*ny + nx - 2
            # Next representable fraction avoids floating-point floor ambiguity.
            p = replace(CASE_2D, shape=(nx, ny),
                        fraction=float(np.nextafter(target/(nx*ny), 1.0)))
            for _ in range(5):
                density = rng.random(p.shape)
                mask = connected_projection(p, density)
                self.assertEqual(int(mask.sum()), target)
                self.assertTrue(mask[p.pads()].all())
                np.testing.assert_array_equal(mask, connected_projection(p, density))

    def test_actual_2d_and_3d_physics_on_non_neural_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "fixture"
            result = score_density(out, CASE_2D, np.ones(CASE_2D.shape))
            self.assertTrue(result["fem_2d"]["feasible"])
            self.assertTrue(result["fem_3d"]["feasible"])
            self.assertEqual(result["fem_calls"], 2)
            fields = np.load(out / "fem_3d.npz", allow_pickle=False)
            self.assertEqual(fields["points"].shape[1], 3)
            self.assertEqual(fields["cells"].shape[1], 4)
            self.assertEqual(fields["mask"].shape, CASE_3D.shape)
            self.assertGreater(result["fem_3d"]["compliance"], 0)
