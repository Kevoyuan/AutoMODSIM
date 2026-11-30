import tempfile
import time
import unittest
from pathlib import Path
from automodsim.source_discovery import BASELINE,validate_source,parse_response,executable
from automodsim.native_3d import PROBLEM
from automodsim.engine import episode

class SourceDiscoveryTests(unittest.TestCase):
    def test_real_multistatement_code(self):
        text="def rank(x, y, z, energy, nearby, occupied, step, jitter):\n    a = abs(y) + abs(z)\n    if step > 0:\n        a = nearby - energy + occupied\n    return a + jitter\n"
        self.assertIn("if step > 0",parse_response(chr(96)*3+"python\n"+text+chr(96)*3))
        with tempfile.TemporaryDirectory() as t:
            best,trace=episode(PROBLEM,11,3,executable(text),Path(t)/"episode",time.monotonic()+60)
            self.assertTrue(best)
            self.assertEqual(sum(r["fem_calls"] for r in trace),3)
            self.assertTrue(all(r["feasible"] for r in trace))
    def test_reject_unsafe_code(self):
        for body in ("return x.__class__","return open('x')","import os\n    return x",
                     "while x:\n        x=0\n    return x","return 2 ** 1000"):
            with self.subTest(body=body),self.assertRaises((ValueError,SyntaxError)):
                validate_source("def rank(x,y,z,energy,nearby,occupied,step,jitter):\n    "+body)
    def test_reference_is_valid(self):
        self.assertIn("def propose_design",executable(BASELINE))
