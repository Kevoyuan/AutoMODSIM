import tempfile
import subprocess
from unittest.mock import patch
from automodsim.engine import save
from pathlib import Path
import unittest
from automodsim.cross_problem import CASES,source_case,simp_case,summarize,normalized
from automodsim.source_discovery import BASELINE

class CrossProblemTests(unittest.TestCase):
    def test_new_domains_with_real_fem(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)
            for name,p in CASES.items():
                r=source_case(p,47,dict(id="reference",source=BASELINE),out/name)
                self.assertTrue(r["complete"])
                self.assertEqual(r["binary_fem_calls"],3)
            r=simp_case(CASES["long_single_y"],out/"simp")
            self.assertEqual(r["soft_fem_calls"]+r["binary_fem_calls"],3)
            self.assertTrue(r["complete"])

    def test_matched_seed_and_case_aggregation(self):
        r=dict(method="simp",case="a",seed=None,complete=True,normalized_compliance=3.,
               soft_fem_calls=2,binary_fem_calls=1)
        self.assertIsNone(summarize([r],["simp"],["a","b"],[47,83])[0]["score"])
        self.assertEqual(summarize([r,dict(r,case="b")],["simp"],["a","b"],[47,83])[0]["score"],3.)
        self.assertEqual(normalized(6,2),3)

    def test_source_transfer_partial_timeout_retains_evidence(self):
        for exc in (TimeoutError("FEM deadline"),subprocess.TimeoutExpired("worker",1)):
            with self.subTest(exc=type(exc).__name__),tempfile.TemporaryDirectory() as t:
                out=Path(t)/"episode"
                def timed(problem,seed,budget,source,folder,deadline,**kw):
                    folder.mkdir()
                    save(folder/"trace.json",[dict(fem_calls=1),dict(fem_calls=1)])
                    save(folder/"best.json",dict(compliance=.25))
                    raise exc
                with patch("automodsim.cross_problem.episode",side_effect=timed):
                    r=source_case(CASES["long_single_y"],47,dict(id="reference",source=BASELINE),out)
                self.assertFalse(r["complete"])
                self.assertEqual(r["binary_fem_calls"],2)
                self.assertEqual(r["compliance"],.25)
                self.assertIn(type(exc).__name__,r["error"])
