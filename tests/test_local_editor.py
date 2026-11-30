import hashlib
import tempfile
from unittest.mock import patch
from pathlib import Path
import time
import unittest

from automodsim.local_editor import parse_response, render_source, expression, RANK_NAMES, generated_policy
import numpy as np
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

    def test_max_width_is_real_interior_feature(self):
        candidates = fixture_candidates()
        received = []
        def rank(proxy, neural, min_width, mean_width, max_width, roughness, step):
            received.append((min_width, mean_width, max_width))
            return proxy / max(max_width, 0.001)
        generated_policy(dict(candidates=candidates, trials=[], step=0), rank, None)
        for row, features in zip(candidates, received):
            widths = np.asarray(row["mask"], dtype=bool)[1:-1].mean(axis=1)
            np.testing.assert_allclose(features, (widths.min(), widths.mean(), widths.max()))

    def test_previous_live_formula_contract_regression(self):
        # Actual rejected text from the earlier live run is a regression fixture,
        # not a replacement for new model inference.
        _, rank, swap = parse_response(
            "HYPOTHESIS: Test width and energy.\n"
            "RANK: (proxy - min_width) / max_width\n"
            "SWAP: abs(remove_energy - add_energy) / max(remove_energy, add_energy)")
        with tempfile.TemporaryDirectory() as tmp:
            best, trace = episode(11, fixture_candidates(), render_source(rank, swap),
                                  Path(tmp)/"trial", 2, time.monotonic()+30)
            self.assertEqual(sum(r["fem_calls"] for r in trace), 2)
            self.assertTrue(best["feasible"])

    def test_unknown_feature_has_diagnostic(self):
        with self.assertRaisesRegex(ValueError, "unsupported name: imaginary_width"):
            expression("proxy + imaginary_width", RANK_NAMES)

    def test_incomplete_response_fails(self):
        with self.assertRaises(ValueError):
            parse_response("HYPOTHESIS: test\nRANK: proxy")

    def test_snapshot_verified_before_model_loading(self):
        from automodsim.local_editor import verify_model_snapshot, MODEL_CONFIG_FILES
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            weight=root/"model.safetensors"
            weight.write_bytes(b"good")
            for name in MODEL_CONFIG_FILES:
                (root/name).write_bytes(name.encode())
            expected=hashlib.sha256(b"good").hexdigest()
            with patch("automodsim.local_editor.MODEL_WEIGHT_MANIFEST",{"model.safetensors":(4,expected)}):
                record=verify_model_snapshot(root)
                self.assertTrue(record["weights_verified"])
                self.assertEqual(record["weight_sha256"],{"model.safetensors":expected})
                self.assertEqual(set(record["ancillary_sha256"]),set(MODEL_CONFIG_FILES))
                weight.write_bytes(b"evil")
                with self.assertRaisesRegex(ValueError,"SHA256"):
                    verify_model_snapshot(root)
                weight.write_bytes(b"x")
                with self.assertRaisesRegex(ValueError,"size"):
                    verify_model_snapshot(root)
                weight.write_bytes(b"good")
                (root/"tokenizer.json").unlink()
                with self.assertRaisesRegex(ValueError,"missing"):
                    verify_model_snapshot(root)
                (root/"extra.safetensors").write_bytes(b"extra")
                with self.assertRaisesRegex(ValueError,"file set"):
                    verify_model_snapshot(root)
