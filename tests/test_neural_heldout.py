"""Model-free regression checks of the held-out physics and frozen contract."""
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from automodsim.neural_heldout import CASES, normalized, summarize
from automodsim.neural_research import episode, planar_problem, stiffness_proxy, strategy_source
from automodsim.local_editor import render_source
from automodsim.pretrained_oat import connected_projection


class HeldoutTests(unittest.TestCase):
    def test_new_domains_use_dynamic_shape_and_volume(self):
        for problem in CASES.values():
            planar = planar_problem(problem)
            candidates = []
            for i, kind in enumerate(("oat", "oat", "random", "random")):
                mask = connected_projection(planar, np.random.default_rng(i).random(planar.shape))
                candidates.append(dict(index=i, kind=kind, mask=mask.tolist(), proxy=stiffness_proxy(mask)))
            for source in (strategy_source("hybrid"),
                           render_source("proxy/(max_width+0.01)", "remove_energy-add_energy")):
                with tempfile.TemporaryDirectory() as tmp:
                    best, trace = episode(47, candidates, source, Path(tmp)/"trial",
                                          2, time.monotonic()+30, problem=problem)
                    self.assertEqual(sum(r["fem_calls"] for r in trace), 2)
                    self.assertTrue(best["feasible"])
                    self.assertEqual(trace[1]["parent"], 0)
                    self.assertEqual(np.shape(best["mask"]), planar.shape)
                    self.assertEqual(np.sum(best["mask"]), int(np.prod(planar.shape)*planar.fraction))
                    fields = np.load(Path(tmp)/"trial"/"best.npz")
                    self.assertEqual(fields["mask"].shape, problem.shape)
                    self.assertGreater(normalized(problem, best["compliance"]), 0)

    def test_missing_or_incomplete_episode_never_scores(self):
        row = dict(strategy="hybrid", complete=True, normalized=1.5, fem_calls=2)
        self.assertIsNone(summarize([row], ["hybrid"], 2)[0]["score"])
        self.assertIsNone(summarize([row, dict(row, complete=False)], ["hybrid"], 2)[0]["score"])
        self.assertEqual(summarize([row, row], ["hybrid"], 2)[0]["score"], 1.5)
