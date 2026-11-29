import tempfile
from pathlib import Path
import time
import unittest

from automodsim.local_editor import parse_response, render_source, expression, RANK_NAMES
from automodsim.neural_research import episode
from test_neural_research import fixture_candidates


class LocalEditorTests(unittest.TestCase):
    def test_formula_contract_and_source(self):
        h, rank, swap = parse_response("HYPOTHESIS: Reward wider sections.\nRANK: proxy/(min_width+0.1)\nSWAP: remove_energy-add_energy+0.1*distance")
        self.assertIn("wider", h)
        source = render_source(rank, swap)
        self.assertIn("def propose_design", source)
        self.assertIn("min_width", source)

    def test_reject_unsafe_or_constant(self):
        for value in ("__import__('os')", "proxy.__class__", "proxy**100", "3", "proxy[0]"):
            with self.subTest(value=value), self.assertRaises((ValueError, SyntaxError)):
                expression(value, RANK_NAMES)

    def test_generated_rule_uses_real_fixed_budget_fem(self):
        source = render_source("proxy/(min_width+0.1)", "remove_energy-add_energy+0.1*distance")
        with tempfile.TemporaryDirectory() as tmp:
            best, trace = episode(11, fixture_candidates(), source, Path(tmp)/"trial",
                                  2, time.monotonic()+30)
            self.assertEqual(sum(r["fem_calls"] for r in trace), 2)
            self.assertTrue(best["feasible"])
            self.assertEqual(trace[1]["parent"], 0)

    def test_incomplete_response_fails(self):
        with self.assertRaises(ValueError):
            parse_response("HYPOTHESIS: test\nRANK: proxy")
