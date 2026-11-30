import tempfile
from pathlib import Path
import unittest
import numpy as np
from automodsim.simp import SIMP,optimize,convergence
from automodsim.native_3d import PROBLEM
from automodsim.fem import evaluate

class SIMPTests(unittest.TestCase):
    def test_solid_reference_and_gradient(self):
        solver=SIMP()
        c,_,_,loads=solver.solve(np.ones(solver.ncells))
        m,_=evaluate(PROBLEM,PROBLEM.domain())
        np.testing.assert_allclose(loads,m["by_load"],rtol=1e-9)
        x=solver.initial()
        c,dc,rho,_=solver.solve(x)
        self.assertAlmostEqual(rho.mean(),PROBLEM.fraction,places=8)
        idx=np.flatnonzero(solver.free_density)[20]
        a=x.copy();b=x.copy();a[idx]+=1e-5;b[idx]-=1e-5
        numeric=(solver.solve(a)[0]-solver.solve(b)[0])/2e-5
        np.testing.assert_allclose(dc[idx],numeric,rtol=1e-4,atol=1e-8)
        np.testing.assert_allclose(dc[solver.pad],0)
        y=solver.update(x,dc)
        self.assertLessEqual(solver.physical(y).mean(),PROBLEM.fraction+1e-8)
        self.assertTrue(np.all(y[solver.pad]==1))
        self.assertLessEqual(np.max(abs(y-x)),.2000001)

    def test_actual_binary_and_frozen_mesh(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)
            result=optimize(PROBLEM,out/"simp",2)
            self.assertEqual(result["total_fem_calls"],4)
            self.assertTrue(result["best"]["feasible"])
            with np.load(out/"simp"/"best.npz",allow_pickle=False) as data:
                rows=convergence(PROBLEM,data["mask"],out/"convergence")
            self.assertEqual(len(rows),2)
            self.assertAlmostEqual(rows[0]["volume"],rows[1]["volume"],places=7)
            self.assertGreater(rows[1]["tetrahedra"],rows[0]["tetrahedra"])
            self.assertAlmostEqual(rows[0]["compliance"],result["best"]["compliance"],places=9)
