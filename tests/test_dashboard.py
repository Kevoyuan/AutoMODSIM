import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

from automodsim.dashboard import mesh_record,payload,render
from automodsim.fem import evaluate
from automodsim.native_3d import PROBLEM

class DashboardTests(unittest.TestCase):
    def test_real_fields_and_missing_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            metrics,fields=evaluate(PROBLEM,PROBLEM.domain())
            np.savez_compressed(root/"solid.npz",**fields)
            np.save(root/"sdf.npy",np.arange(24).reshape(2,3,4))
            (root/"history.json").write_text(json.dumps([
                dict(id="exp_000",decision="keep",score=metrics["compliance"]),
                dict(id="exp_001",decision="discard",score=None,error="failed")]))
            data=payload([root])
            m=data["meshes"][0]
            self.assertEqual(m["load_count"],2)
            self.assertEqual(len(m["face_stress"]),len(m["faces"]))
            self.assertGreater(len(m["faces"]),0)
            np.testing.assert_allclose(m["stress_p95"],np.percentile(fields["von_mises"],95,axis=0))
            self.assertEqual(data["sdfs"][0]["shape"],[2,3,4])
            self.assertIsNone(data["histories"][0]["rows"][1]["score"])
    def test_bad_mesh_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"bad.npz"
            np.savez(p,points=np.zeros((4,3)),cells=np.array([[0,1,2,9]]),
                     displacement=np.zeros((4,3,1)),von_mises=np.zeros((1,1)))
            with self.assertRaises(ValueError):
                mesh_record(p,"bad")
    def test_offline_export_and_escape(self):
        try:
            import plotly
        except ImportError:
            self.skipTest("optional dashboard dependency unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"viewer.html"
            render(dict(meshes=[],sdfs=[],summaries=[],histories=[dict(label="</script>",rows=[])]),p)
            html=p.read_text()
            self.assertIn(r"\u003c/script\u003e",html)
            self.assertIn("Plotly.react",html)
            self.assertNotIn("/*PLOTLY*/",html)
            with self.assertRaises(FileExistsError):
                render({},p)
