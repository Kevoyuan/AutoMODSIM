"""Model-free numerical fixtures; no fake neural inference."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
from automodsim.native_3d import (PROBLEM,grid_coordinates,align_field,axial_variation,
    connected_projection_3d,score)


class Native3DTests(unittest.TestCase):
    def test_xyz_alignment(self):
        coords=grid_coordinates(PROBLEM.shape,2)
        self.assertEqual(coords.shape,tuple(n*2 for n in PROBLEM.shape)+(3,))
        field=coords[...,0]+2*coords[...,1]+3*coords[...,2]
        aligned=align_field(field,PROBLEM.shape,2)
        ref=grid_coordinates(PROBLEM.shape,1)
        np.testing.assert_allclose(aligned,ref[...,0]+2*ref[...,1]+3*ref[...,2],atol=2e-7)
        self.assertTrue(all(v>0 for v in axial_variation(aligned)))
        with self.assertRaises(ValueError):
            align_field(field[:,:,0],PROBLEM.shape,2)

    def test_connected_projection_full_3d(self):
        rho=np.random.default_rng(42).random(PROBLEM.shape)
        a=connected_projection_3d(PROBLEM,rho)
        b=connected_projection_3d(PROBLEM,rho)
        np.testing.assert_array_equal(a,b)
        self.assertTrue(a[PROBLEM.pads()].all())
        self.assertEqual(a.sum(),int(PROBLEM.domain().sum()*PROBLEM.fraction))
        self.assertGreater(axial_variation(a)[2],0)
        with self.assertRaises(ValueError):
            connected_projection_3d(PROBLEM,rho*float("nan"))

    def test_actual_multiload_fem_on_non_neural_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"candidate"
            result=score(out,PROBLEM,np.random.default_rng(42).random(PROBLEM.shape))
            self.assertTrue(result["metrics"]["feasible"])
            self.assertEqual(result["fem_calls"],1)
            self.assertEqual(len(result["metrics"]["by_load"]),2)
            fields=np.load(out/"fem_3d.npz",allow_pickle=False)
            self.assertEqual(fields["mask"].shape,PROBLEM.shape)
            self.assertEqual(fields["cells"].shape[1],4)
            np.testing.assert_allclose(result["metrics"]["reactions_N"],
                [[0,10,0],[0,0,10]],atol=1e-7)
