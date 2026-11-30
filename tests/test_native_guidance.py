"""Numerical tests, not simulated pretrained evidence."""
import unittest
import numpy as np
from automodsim.native_3d import PROBLEM
from automodsim.native_guidance import SoftElasticity3D,point_support,correct_prediction
from automodsim.fem import evaluate

try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"optional torch unavailable")
class NativeGuidanceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.physics=SoftElasticity3D()

    def test_solid_matches_both_original_loads(self):
        metrics,_=evaluate(PROBLEM,PROBLEM.domain())
        np.testing.assert_allclose(self.physics.reference.numpy(),metrics["by_load"],rtol=1e-9)

    def test_finite_difference_and_pad_gradient(self):
        rho=torch.full(PROBLEM.shape,.65,dtype=torch.float64,requires_grad=True)
        loss,_,_=self.physics.loss(rho)
        grad,=torch.autograd.grad(loss,rho)
        a,b=rho.detach().clone(),rho.detach().clone()
        a[4,2,1]+=.00001
        b[4,2,1]-=.00001
        diff=(self.physics.loss(a)[0]-self.physics.loss(b)[0])/.00002
        self.assertAlmostEqual(float(diff),float(grad[4,2,1]),places=6)
        self.assertEqual(float(grad[0,0,0]),0.)
        self.assertTrue(torch.isfinite(grad).all())

    def test_point_gradient_changes_xyz_not_colors(self):
        generator=torch.Generator().manual_seed(7)
        pred=torch.rand((1,6,32),generator=generator)*1.6-.8
        base=torch.rand((16,3),generator=generator)-.5
        corrected,row=correct_prediction(pred,base,self.physics,.015)
        self.assertTrue(torch.equal(corrected[:,3:],pred[:,3:]))
        self.assertFalse(torch.equal(corrected[:,:3],pred[:,:3]))
        self.assertGreater(row["gradient_rms"],0)
        self.assertLessEqual(row["correction_rms"],.015001)
        self.assertEqual(len(row["soft_compliance_by_load"]),2)
