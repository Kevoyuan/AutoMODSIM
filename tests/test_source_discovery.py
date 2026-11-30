import tempfile
import json
import subprocess
from unittest.mock import patch
import time
import unittest
from pathlib import Path
from automodsim.source_discovery import BASELINE,validate_source,parse_response,executable
from automodsim.native_3d import PROBLEM
from automodsim.engine import episode,save
from automodsim.source_discovery import run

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

    def test_worker_timeout_keeps_partial_trace_and_stops(self):
        for exception in (TimeoutError("FEM deadline"),subprocess.TimeoutExpired("worker",1)):
            with self.subTest(exception=type(exception).__name__),tempfile.TemporaryDirectory() as t:
                out=Path(t)/"run"
                def timed_episode(problem,seed,budget,source,folder,deadline,**kw):
                    folder.mkdir()
                    save(folder/"trace.json",[dict(fem_calls=1,feasible=True,compliance=.1),
                        dict(fem_calls=1,feasible=False,error="timeout")])
                    save(folder/"best.json",dict(compliance=.1))
                    raise exception
                with patch("automodsim.source_discovery.episode",side_effect=timed_episode):
                    result=run(out,revisions=3)
                self.assertEqual(result["stop"],"deadline")
                self.assertIsNone(result["winner"])
                self.assertEqual(result["fem_calls"],2)
                self.assertEqual(result["completed_live"],0)
                history=json.loads((out/"history.json").read_text())
                self.assertEqual(len(history),1)
                self.assertEqual(history[0]["decision"],"discard")
                self.assertIsNone(history[0]["score"])
                self.assertEqual(history[0]["cases"][0]["calls"],2)
                self.assertFalse(history[0]["cases"][0]["complete"])
                self.assertEqual(json.loads((out/"summary.json").read_text()),result)
                self.assertEqual(json.loads((out/"exp_000"/"metrics.json").read_text()),history[0])

    def test_timeout_after_live_winner_preserves_winner_but_rejects_freeze(self):
        from automodsim.cross_problem import freeze
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)/"run"
            calls=0
            first=BASELINE.replace("0.2 * x","0.3 * x")
            second=BASELINE.replace("0.2 * x","0.4 * x")
            def simulated_episode(problem,seed,budget,source,folder,deadline,**kw):
                nonlocal calls
                calls+=1
                folder.mkdir()
                score=.1 if calls<=2 else .09
                trace=[dict(fem_calls=1,feasible=True,compliance=score)
                       for _ in range(budget if calls<=4 else 1)]
                save(folder/"trace.json",trace)
                save(folder/"best.json",dict(compliance=score))
                if calls>4:
                    raise subprocess.TimeoutExpired("worker",1)
                return dict(score=score),trace
            with patch("automodsim.source_discovery.episode",side_effect=simulated_episode), \
                 patch("automodsim.source_discovery.infer",side_effect=[(first,{}),(second,{})]):
                result=run(out,revisions=2)
            self.assertEqual(result["winner"],"exp_001")
            self.assertEqual(result["completed_live"],1)
            self.assertEqual(result["fem_calls"],13)
            self.assertEqual(result["stop"],"deadline")
            self.assertEqual((out/"accepted.py").read_text(),executable(first))
            self.assertEqual(len(json.loads((out/"history.json").read_text())),3)
            with self.assertRaisesRegex(ValueError,"incomplete source research"):
                freeze(out,Path(t)/"frozen")
