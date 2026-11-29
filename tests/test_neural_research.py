"""Model-free contract tests; the optional workflow builds a real OAT pool."""
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from automodsim.neural_research import (
    CASE_2D, decode, episode, mask_hash, propose, stiffness_proxy, strategy_source,
)
from automodsim.pretrained_oat import connected_projection


def fixture_candidates():
    rows = []
    for i, kind in enumerate(("oat", "oat", "random", "random")):
        mask = connected_projection(CASE_2D, np.random.default_rng(i).random(CASE_2D.shape))
        rows.append(dict(index=i, kind=kind, mask=mask.tolist(), proxy=stiffness_proxy(mask)))
    return rows


class NeuralResearchTests(unittest.TestCase):
    def test_policies_choose_source_and_use_proxy(self):
        candidates = fixture_candidates()
        request = dict(candidates=candidates, trials=[], step=0, seed=11)
        self.assertEqual(propose(request, "neural_pool"), {"candidate": 0})
        self.assertEqual(propose(request, "random_pool"), {"candidate": 2})
        self.assertEqual(propose(request, "mixed_ranked")["candidate"],
                         min(candidates, key=lambda c: (c["proxy"],c["index"]))["index"])

    def test_reject_invalid_parent_and_pad_removal(self):
        candidates = fixture_candidates()
        with self.assertRaises(ValueError):
            decode({"candidate": -1}, candidates, [])
        with self.assertRaises(ValueError):
            decode({"parent": 0, "remove": [0,0], "add": [1,1]}, candidates, [])
        parent = dict(feasible=True, mask=candidates[0]["mask"], origin="oat", candidate=0)
        with self.assertRaises(ValueError):
            decode({"parent": 0, "remove": [0,0], "add": [1,1]}, candidates, [parent])

    def test_actual_fixed_budget_fem(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "episode"
            best, trace = episode(11, fixture_candidates(), strategy_source("random_pool"),
                                  out, 2, time.monotonic() + 30)
            self.assertEqual(sum(r["fem_calls"] for r in trace), 2)
            self.assertTrue(best["feasible"])
            self.assertEqual(best["origin"], "random")
            self.assertTrue((out / "best.npz").is_file())

    def test_hybrid_preserves_exact_volume(self):
        with tempfile.TemporaryDirectory() as tmp:
            best, trace = episode(11, fixture_candidates(), strategy_source("hybrid"),
                                  Path(tmp) / "episode", 2, time.monotonic() + 30)
            self.assertEqual(sum(r["fem_calls"] for r in trace), 2)
            self.assertEqual(trace[1]["parent"], 0)
            self.assertNotEqual(trace[0]["mask_sha256"], trace[1]["mask_sha256"])
            self.assertEqual(np.sum(trace[0]["mask"]), np.sum(trace[1]["mask"]))

    def test_duplicate_not_charged(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, trace = episode(11, fixture_candidates(),
                               "def propose_design(r): return {'candidate': 0}",
                               Path(tmp) / "episode", 2, time.monotonic() + 30)
            self.assertEqual([r["fem_calls"] for r in trace], [1,0])
            self.assertIn("duplicate", trace[1]["error"])
