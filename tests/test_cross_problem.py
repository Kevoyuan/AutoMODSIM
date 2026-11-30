import tempfile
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
