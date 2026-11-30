import tempfile
from pathlib import Path
import unittest
import numpy as np
from automodsim.native_3d import PROBLEM,connected_projection_3d
from automodsim.fine_mesh import refine,audit_mask,load_mask
from automodsim.fem import evaluate

class FineMeshTests(unittest.TestCase):
    def test_exact_frozen_volume_and_geometry(self):
        mask=connected_projection_3d(PROBLEM,np.random.default_rng(42).random(PROBLEM.shape))
        p,new=refine(mask,3)
        self.assertEqual(p.shape,(30,15,12))
        self.assertEqual(new.sum(),mask.sum()*27)
        np.testing.assert_array_equal(new[::3,::3,::3],mask)
        with tempfile.TemporaryDirectory() as t:
            rows=audit_mask(mask,Path(t)/"audit")
            self.assertEqual([r["tetrahedra"] for r in rows],[780,6240,21060])
            np.testing.assert_allclose([r["volume"] for r in rows],130)
            self.assertTrue(all(len(r["by_load"])==2 for r in rows))
    def test_reject_wrong_material(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"bad.npz"
            np.savez(p,mask=PROBLEM.domain())
            with self.assertRaises(ValueError):
                load_mask(p,dict(feasible=True,compliance=.1))
