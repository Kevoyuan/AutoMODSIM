"""Model-free adapter checks: no generated fixture is treated as neural evidence."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from automodsim.engineering_3d import EngineeringRequest,make_backend
from automodsim.native_3d import PROBLEM
from automodsim.oat3d_backend import native_cases,export_cases,read_density,verify_weights


class OAT3DAdapterTests(unittest.TestCase):
    def test_exact_native_case_and_separate_loads(self):
        r=EngineeringRequest(replace(PROBLEM,spacing=.5))
        cases=native_cases(r)
        self.assertEqual(list(cases),["load_y","load_z"])
        for name,force in (("load_y",[0,-10,0]),("load_z",[0,0,-10])):
            c=cases[name]
            self.assertEqual(set(c),{"dims","vf","bcs","bc_c","loads","load_v","load_indptr"})
            np.testing.assert_array_equal(c["dims"],[10,5,4])
            self.assertTrue(np.all(c["bcs"][:,0]==0))
            self.assertTrue(np.all(c["bc_c"]==1))
            self.assertTrue(np.all(c["loads"][:,0]==10))
            np.testing.assert_allclose(c["load_v"].sum(axis=0),force,atol=2e-6)
            self.assertEqual(c["load_indptr"].tolist(),[0,len(c["loads"])])
            self.assertAlmostEqual(float(c["vf"]),.65)

    def test_export_and_limits(self):
        r=EngineeringRequest()
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"cases"
            _,m=export_cases(r,out)
            self.assertEqual(m["request_sha256"],r.fingerprint())
            self.assertTrue((out/"load_y.npz").is_file())
            with self.assertRaises(FileExistsError):
                export_cases(r,out)
        for p in (replace(PROBLEM,fraction=1.),replace(PROBLEM,shape=(10,2,4))):
            with self.assertRaises(ValueError):
                native_cases(EngineeringRequest(p))

    def test_native_output_strict_shape_seed_and_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"fixture.npz"
            valid=np.full(PROBLEM.shape,.4,dtype=np.float16)
            np.savez(p,density=valid,seed=np.int64(11))
            np.testing.assert_allclose(read_density(p,PROBLEM.shape,11),valid)
            with self.assertRaises(ValueError):
                read_density(p,PROBLEM.shape,12)
            np.savez(p,density=valid*3,seed=np.int64(11))
            with self.assertRaises(ValueError):
                read_density(p,PROBLEM.shape,11)

    def test_no_cpu_diffusion_or_missing_weight_fallback(self):
        with self.assertRaisesRegex(RuntimeError,"no fallback"):
            make_backend("oat3d")
        with self.assertRaisesRegex(ValueError,"CUDA"):
            make_backend("oat3d",upstream="/unused",weights="/unused",
                weight_manifest="/unused",gpu_python="/unused",device="cpu")
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"manifest.json"
            p.write_text(json.dumps(dict(repository="ggrayt/OAT3D_weights",revision="a"*40,files=[])))
            with self.assertRaises(ValueError):
                verify_weights(tmp,p)
