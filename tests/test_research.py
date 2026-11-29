import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from design import propose
from evaluator import evaluate, solve
from prepare import SPEC
from research import run


class BenchmarkTests(unittest.TestCase):
    def test_baseline(self):
        metrics = evaluate(propose(SPEC, 0, None))
        self.assertAlmostEqual(metrics["vertical"], 563.24640344, places=5)
        self.assertAlmostEqual(metrics["horizontal"], 6.33033055, places=6)
        self.assertEqual(metrics["solid_cells"], 192)

    def test_invalid_masks(self):
        baseline = np.array(propose(SPEC, 0, None))
        disconnected = baseline.copy()
        disconnected[0, 0] = 1
        disconnected[3, 0] = 0
        for mask in (baseline[:1], baseline * 2, baseline * 0, disconnected):
            with self.subTest(shape=mask.shape, volume=mask.sum()):
                with self.assertRaises(ValueError):
                    evaluate(mask)

    def test_single_triangle_analytical(self):
        # Only x displacement of node (1,0) is free. Kxx = E/(2*(1-nu^2)).
        points = np.array([[0, 0], [1, 0], [0, 1]])
        loads = np.zeros((6, 2))
        loads[2] = [1, 2]
        free = np.arange(6) == 2
        compliance = solve(points, np.array([[0, 1, 2]]), np.array([3]), 0.3, free, loads)
        np.testing.assert_allclose(compliance, np.array([1, 4]) * 2 * (1-0.3**2) / 3)


class ResearchTests(unittest.TestCase):
    def test_repeatable_demo_and_replay(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            first = run(root / "first")
            second = run(root / "second")
            self.assertEqual(first, second)
            self.assertEqual(first["trial"], 1)
            records = [json.loads(p.read_text()) for p in sorted((root / "first").glob("*/result.json"))]
            self.assertEqual([r["decision"] for r in records], ["keep", "keep"] + ["discard"] * 4)
            self.assertEqual(evaluate(first["mask"]), first["metrics"])

    def test_agent_keeps_improvement_and_discards_invalid_edit(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            root = Path(folder)
            agent = root / "agent.py"
            agent.write_text(
                "import json\nfrom pathlib import Path\n"
                "trial = json.loads(Path('request.json').read_text())['trial']\n"
                "design = Path('design.py')\n"
                "if trial == 1:\n"
                "    design.write_text(design.read_text() + '\\n# agent revision\\n')\n"
                "else:\n"
                "    assert '# agent revision' in design.read_text()\n"
                "    design.write_text('def propose(**kwargs): return []\\n')\n"
            )
            result = run(root / "run", trials=2, agent=[sys.executable, str(agent)])
            self.assertEqual(result["trial"], 1)
            rejected = json.loads((root / "run/0002/result.json").read_text())
            self.assertEqual(rejected["decision"], "discard")
            self.assertIn("binary", rejected["error"])
            self.assertEqual(rejected["incumbent_trial"], 1)


if __name__ == "__main__":
    unittest.main()
