"""Individual JSON ledger records survive failed updates."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from toporesearch.engine import save


class AtomicLedgerTests(unittest.TestCase):
    def test_successful_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.json"
            save(path, {"calls": 1})
            save(path, {"calls": 2})
            self.assertEqual(json.loads(path.read_text()), {"calls": 2})
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_failed_replace_or_sync_retains_previous_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.json"
            save(path, {"calls": 1})
            for target in ("toporesearch.engine.os.replace", "toporesearch.engine.os.fsync"):
                with self.subTest(target=target), patch(target, side_effect=OSError("disk failure")):
                    with self.assertRaises(OSError):
                        save(path, {"calls": 2})
                self.assertEqual(json.loads(path.read_text()), {"calls": 1})
                self.assertEqual(list(path.parent.iterdir()), [path])

    def test_nonfinite_data_does_not_replace_valid_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.json"
            save(path, {"calls": 1})
            with self.assertRaises(ValueError):
                save(path, {"calls": float("nan")})
            self.assertEqual(json.loads(path.read_text()), {"calls": 1})
            self.assertEqual(list(path.parent.iterdir()), [path])
