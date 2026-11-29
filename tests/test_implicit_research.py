"""Unit tests for the implicit research contract (synthetic solver fixture only)."""
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from automodsim.implicit_research import CASES, episode, propose, run, source_for
from automodsim.implicit import EllipticHole


class ImplicitResearchTests(unittest.TestCase):
    def test_policies_produce_valid_parameters(self):
        for method in ("random", "adaptive", "constant_area"):
            for p in CASES.values():
                size = np.asarray(p.shape) * p.spacing
                for step in range(10):
                    request = dict(step=step, seed=11, size_mm=size.tolist(),
                                   volume_cap=p.fraction, best=None)
                    value = propose(request, method)
                    EllipticHole(**value).validate(size)
                    self.assertLessEqual(EllipticHole(**value).analytic_volume(size) /
                                         np.prod(size), p.fraction)

    def test_invalid_proposal_does_not_charge_physics(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "episode"
            with patch("automodsim.implicit_research.evaluate_candidate") as solver:
                best, trace = episode(CASES["cantilever_3d"], 11, 1,
                    "def propose_design(request): return {'rx': 99, 'ry': 1}",
                    out, time.monotonic() + 30, 0.35)
            solver.assert_not_called()
            self.assertIsNone(best)
            self.assertEqual(trace[0]["mesh_calls"], 0)
            self.assertEqual(trace[0]["fem_calls"], 0)

    def test_solver_failure_is_charged_and_archived(self):
        def fail(*args, on_fem, **kwargs):
            on_fem()
            raise ArithmeticError("synthetic singular solver fixture")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "episode"
            with patch("automodsim.implicit_research.evaluate_candidate", side_effect=fail):
                best, trace = episode(CASES["cantilever_3d"], 11, 1,
                    source_for("adaptive"), out, time.monotonic() + 30, 0.35)
            self.assertIsNone(best)
            self.assertEqual(trace[0]["mesh_calls"], 1)
            self.assertEqual(trace[0]["fem_calls"], 1)
            self.assertIn("singular", json.loads((out / "trace.json").read_text())[0]["error"])

    def test_editor_rejection_preserves_accepted_source(self):
        try:
            from physicsnemo.mesh.generate import mesh_implicit_domain
        except ImportError as exc:
            self.skipTest(f"optional integration unavailable: {exc}")

        # Fixture tests orchestration only. The workflow separately executes real FEM.
        def fixture(problem, shape, h, seed, *, on_fem):
            on_fem()
            return {"feasible": True, "compliance": 1.0, "fraction": 0.7}, {"points": np.zeros((1, 3))}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            editor = root / "editor.py"
            editor.write_text(
                "import json\nfrom pathlib import Path\n"
                "assert json.loads(Path('contract.json').read_text())['kind'] == 'implicit'\n"
                "assert json.loads(Path('evidence.json').read_text())\n"
                "Path('hypothesis.md').write_text('Reject an invalid geometry')\n"
                "Path('design.py').write_text('def propose_design(r): return dict(rx=99, ry=1)')\n"
            )
            with patch("automodsim.implicit_research.evaluate_candidate", side_effect=fixture):
                result = run(root / "run", iterations=2, budget=1, total_proposals=4,
                             seeds=(11,), agent=[sys.executable, str(editor)])
            self.assertEqual(result["winner"], "exp_000")
            self.assertEqual(result["proposals"], 4)
            self.assertEqual(result["fem_calls"], 2)
            self.assertEqual((root / "run" / "accepted.py").read_text(), source_for("random"))
            history = json.loads((root / "run" / "history.json").read_text())
            self.assertEqual(history[-1]["decision"], "discard")
