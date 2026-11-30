"""Contract tests and genuine FEM fixtures, not a neural inference substitute."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

from automodsim.engineering_3d import (EngineeringRequest,GeneratedField,
    export_request,evaluate_generated,make_backend,run)
from automodsim.native_3d import PROBLEM

class Engineering3DTests(unittest.TestCase):
    def test_exact_engineering_conditions(self):
        request=EngineeringRequest()
        a=request.arrays()
        self.assertEqual(a["domain"].shape,(10,5,4))
        self.assertEqual(a["forces_N"].shape,(2,len(a["points_mm"]),3))
        np.testing.assert_allclose(a["forces_N"].sum(axis=1),[[0,-10,0],[0,0,-10]])
        np.testing.assert_array_equal(a["fixed_dofs"][:,0],a["points_mm"][:,0]==0)
        self.assertTrue(np.all(a["fixed_dofs"]==a["fixed_dofs"][:,0,None]))
        self.assertTrue(np.all(a["forces_N"][:,a["points_mm"][:,0]!=10,:]==0))
        self.assertEqual(request.metadata()["target_cells"],130)
        self.assertNotEqual(request.fingerprint(),EngineeringRequest(replace(PROBLEM,force=11.)).fingerprint())

    def test_export_and_single_load(self):
        request=EngineeringRequest(replace(PROBLEM,name="cantilever_3d",shape=(8,4,3)))
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"packet"
            meta=export_request(request,out)
            self.assertEqual(json.loads((out/"conditions.json").read_text())["load_labels"],["-Y"])
            with np.load(out/"conditions.npz",allow_pickle=False) as a:
                self.assertEqual(a["forces_N"].shape[0],1)
                np.testing.assert_allclose(a["forces_N"].sum(axis=1),[[0,-10,0]])
            self.assertEqual(meta["condition_sha256"],request.fingerprint())

    def test_actual_fem_and_wrong_request_rejected(self):
        request=EngineeringRequest()
        field=np.random.default_rng(42).random(request.problem.shape)
        candidate=GeneratedField(field,{"test_fixture":True},request.fingerprint())
        with tempfile.TemporaryDirectory() as tmp:
            result=evaluate_generated(request,candidate,Path(tmp)/"real-fem")
            self.assertEqual(result["fem_calls"],1)
            self.assertEqual(result["projected_cells"],130)
            self.assertEqual(len(result["metrics"]["by_load"]),2)
            with self.assertRaises(ValueError):
                evaluate_generated(EngineeringRequest(seed=12),candidate,Path(tmp)/"wrong")

    def test_explicit_capability_gate_and_unavailable_model(self):
        with self.assertRaisesRegex(RuntimeError,"no fallback"):
            make_backend("oat3d")
        backend=make_backend("point-e",upstream="/unused")
        self.assertFalse(backend.engineering_conditioned)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"no-inference"
            with self.assertRaisesRegex(ValueError,"allow_generic"):
                run(EngineeringRequest(),backend,out)
            self.assertFalse(out.exists())

    def test_invalid_engineering_request(self):
        for p in (replace(PROBLEM,fraction=.01),replace(PROBLEM,name="bracket_3d"),
                  replace(PROBLEM,force=float("nan")),replace(PROBLEM,shape=(2,2,2))):
            with self.subTest(p=p),self.assertRaises(ValueError):
                EngineeringRequest(p)
