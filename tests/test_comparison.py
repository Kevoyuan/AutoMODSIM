"""Regression tests for the two independent budget protocols."""

import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from toporesearch.comparison import compare, frozen_source, replay_comparison, summarize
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
        audited = dict(row, audit_normalized_compliance=1.5, audit_fem_calls=1, audit_status="complete")
        failed_audit = dict(audited, audit_normalized_compliance=None, audit_status="failed")
        self.assertIsNone(summarize([audited, failed_audit], ("fem",), ("random",), audit=True)[0]["score"])
        self.assertIsNone(summarize([dict(audited, complete=False)], ("fem",), ("random",), audit=True)[0]["score"])
        self.assertEqual(summarize([audited], ("fem",), ("random",), audit=True)[0]["score"], 1.5)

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

    def test_freeze_and_replay_verify_inputs_and_audit_the_winner(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "toporesearch.comparison.suite_cases",
            return_value={"tiny": CASES["cantilever_2d"]},
        ):
            root = Path(tmp)
            source = root / "strategy.py"
            source.write_bytes(strategy_source("numerical").encode())
            frozen = root / "frozen"
            with patch("toporesearch.comparison.episode", side_effect=AssertionError("freeze ran FEM")):
                config = compare(frozen, suite="development", mode="fem", budget=1,
                                 seeds=(11,), strategy_file=source, audit_refinement=2, freeze_only=True)
            manifest = frozen / "config.json"
            original_config = manifest.read_bytes()
            self.assertEqual(json.loads((frozen / "status.json").read_text())["status"], "frozen")
            self.assertFalse((frozen / "episodes.json").exists())
            source.unlink()
            copied_source = frozen / "sources" / "accepted.py"
            original_source = copied_source.read_bytes()
            out = root / "results"

            save_config = json.loads(original_config)
            manifest.write_text(json.dumps(dict(save_config, budget=2)))
            with self.assertRaisesRegex(ValueError, "manifest checksum mismatch"):
                replay_comparison(out, manifest)
            manifest.write_bytes(original_config)

            copied_source.write_bytes(original_source + b"# altered")
            with self.assertRaisesRegex(ValueError, "strategy source changed"):
                replay_comparison(out, manifest)
            copied_source.write_bytes(original_source)
            with patch("toporesearch.comparison.fingerprints", return_value={"fem.py": "changed"}):
                with self.assertRaisesRegex(ValueError, "evaluator, or runtime differ"):
                    replay_comparison(out, manifest)
            self.assertFalse(out.exists())

            results = replay_comparison(out, manifest)
            self.assertEqual(json.loads((out / "config.json").read_text()), save_config)
            self.assertEqual(json.loads((out / "status.json").read_text())["manifest_sha256"],
                             config["manifest_sha256"])
            rows = json.loads((out / "episodes.json").read_text())
            row = next(row for row in rows if row["strategy"] == "accepted")
            summary = next(row for row in results if row["strategy"] == "accepted")
            self.assertEqual(row["audit_status"], "complete")
            self.assertEqual(row["fem_calls"], 1)
            self.assertEqual(row["audit_fem_calls"], 1)
            self.assertEqual(row["audit_refinement"], 2)
            self.assertEqual(len(row["winner_mask_sha256"]), 64)
            self.assertEqual(summary["score"], row["audit_normalized_compliance"])
            with self.assertRaises(FileExistsError):
                replay_comparison(out, manifest)
