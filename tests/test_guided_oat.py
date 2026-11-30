"""Real numerical gradient checks, without downloading neural weights."""
import unittest
import numpy as np
from automodsim.guided_oat import SoftElasticity, soft_density
from automodsim.pretrained_oat import CASE_2D
from automodsim.fem import evaluate

try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"optional torch unavailable")
class GuidanceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.physics=SoftElasticity()

    def test_solid_matches_original_solver(self):
        m,_=evaluate(CASE_2D,CASE_2D.domain())
        self.assertAlmostEqual(self.physics.reference,m["compliance"],places=9)

    def test_autograd_matches_finite_difference(self):
        rho=torch.full(CASE_2D.shape,0.65,dtype=torch.float64,requires_grad=True)
        loss,_,_=self.physics.loss(rho)
        g,=torch.autograd.grad(loss,rho)
        eps=1e-5
        a,b=rho.detach().clone(),rho.detach().clone()
        a[4,2]+=eps
        b[4,2]-=eps
        fd=(self.physics.loss(a)[0]-self.physics.loss(b)[0])/(2*eps)
        self.assertAlmostEqual(float(g[4,2]),float(fd),places=6)
        self.assertEqual(float(g[0,0]),0.0)
        self.assertLess(float(self.physics.loss(rho.detach()-0.01*g)[0]),float(loss))

    def test_density_axis_and_grad(self):
        raw=torch.arange(96,dtype=torch.float64).reshape(6,16)/96
        raw.requires_grad_()
        rho=soft_density(raw,CASE_2D,1)
        np.testing.assert_allclose(rho.detach().numpy(),
            torch.sigmoid(4*(raw.detach()-0.5)).T.numpy())
        rho.sum().backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
