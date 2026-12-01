"""Regression tests for the two independent budget protocols."""

import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from toporesearch.comparison import compare, frozen_source, summarize
from toporesearch.engine import episode, fingerprints, strategy_source
from toporesearch.problems import CASES


class ComparisonTests(unittest.TestCase):
    def test_equal_fem_cap_skips_invalid_proposals(self):
        p = CASES["cantilever_3d"]
        source = strategy_source("numerical").replace(
            '    return next_candidate(request, "numerical")',
            '    if request["step"] == 0: return {"mask": []}\n'
            '    request = dict(request, step=0)\n'
            '    return next_candidate(request, "numerical")',
        )
        with tempfile.TemporaryDirectory() as tmp:
            best, trace = episode(p, 11, 5, source, Path(tmp) / "episode",
                                  time.monotonic() + 30, fem_limit=2)
            self.assertEqual(len(trace), 3)
            self.assertEqual([r["fem_calls"] for r in trace], [0, 1, 1])
            self.assertIsNotNone(best)

    def test_incomplete_or_infeasible_never_wins(self):
        row = dict(mode="fem", strategy="random", complete=True,
                   normalized_compliance=1.0, proposals=2, fem_calls=2,
                   feasible_candidates=1)
        for incomplete in (
            dict(row, complete=False),
            dict(row, normalized_compliance=None),
        ):
            s = summarize([row, incomplete], ("fem",), ("random",))[0]
            self.assertIsNone(s["score"])
        self.assertEqual(summarize([row], ("fem",), ("random",))[0]["score"], 1.0)

    def test_frozen_source_hash_guard(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = strategy_source("numerical")
            (root / "accepted.py").write_text(source)
            (root / "config.json").write_text(json.dumps({"protected_sha256": fingerprints()}))
            (root / "summary.json").write_text(json.dumps({"winner": "exp_000", "status": "complete"}))
            (root / "exp_000").mkdir()
            (root / "exp_000" / "metrics.json").write_text(json.dumps({
                "decision": "keep", "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            }))
            self.assertEqual(frozen_source(root), source)
            (root / "summary.json").write_text(json.dumps({"winner": "exp_000", "status": "partial"}))
            with self.assertRaisesRegex(ValueError, "no complete accepted"):
                frozen_source(root)
            (root / "summary.json").write_text(json.dumps({"winner": "exp_000", "status": "complete"}))
            (root / "accepted.py").write_text(source + "# changed")
            with self.assertRaisesRegex(ValueError, "source changed"):
                frozen_source(root)

    def test_actual_comparison_small_suite(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "toporesearch.comparison.suite_cases",
            return_value={"tiny": CASES["cantilever_2d"]},
        ):
            out = Path(tmp) / "compare"
            results = compare(out, suite="development", mode="both", budget=1, proposal_cap=3, seeds=(11,))
            self.assertEqual(len(results), 8)
            rows = json.loads((out / "episodes.json").read_text())
            self.assertEqual(len(rows), 8)
            self.assertTrue(all(r["fem_calls"] <= 1 for r in rows))
            self.assertTrue(all(r["proposals"] == 1 for r in rows if r["mode"] == "proposals"))
            self.assertTrue((out / "summary.tsv").is_file())
            self.assertTrue(any(r["complete"] and r["normalized_compliance"] is not None for r in rows))

    def test_heldout_rejects_development_seed_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "heldout"
            for seeds in ((11,), (29, 47)):
                with self.subTest(seeds=seeds), self.assertRaisesRegex(ValueError, "overlap"):
                    compare(out, suite="heldout", seeds=seeds)
                self.assertFalse(out.exists())
