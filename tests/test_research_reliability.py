"""Regressions for numerical failures, deadlines and editor integration."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from scipy.sparse.linalg import MatrixRankWarning

from automodsim.codex_editor import main
from automodsim.engine import episode, invoke, run, strategy_source
from automodsim.fem import evaluate
from automodsim.problems import CASES


class ReliabilityTests(unittest.TestCase):
    def test_singular_system_is_a_candidate_failure(self):
        p = CASES["cantilever_3d"]
        with patch("automodsim.fem.spsolve", side_effect=MatrixRankWarning("singular")):
            with self.assertRaisesRegex(ArithmeticError, "singular stiffness"):
                evaluate(p, p.domain())

    def test_failed_solver_preserves_trace_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "episode"
            with patch("automodsim.engine.evaluate", side_effect=ArithmeticError("singular")):
                best, trace = episode(
                    CASES["cantilever_3d"], 11, 1, strategy_source("numerical"),
                    out, time.monotonic() + 30,
                )
            self.assertIsNone(best)
            self.assertEqual(trace[0]["fem_calls"], 1)
            self.assertEqual(trace[0]["error"], "singular")
            self.assertEqual(json.loads((out / "trace.json").read_text()), trace)

    def test_timeout_preserves_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "episode"
            with patch("automodsim.engine.evaluate", side_effect=TimeoutError("deadline")):
                with self.assertRaises(TimeoutError):
                    episode(
                        CASES["cantilever_3d"], 11, 1, strategy_source("numerical"),
                        out, time.monotonic() + 30,
                    )
            row = json.loads((out / "trace.json").read_text())[0]
            self.assertEqual(row["fem_calls"], 1)
            self.assertIn("deadline", row["error"])

    def test_explicit_environment_forwarding(self):
        cmd = [sys.executable, "-c", "import os; print(os.getenv('AUTOMODSIM_TEST_KEY'))"]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, {"AUTOMODSIM_TEST_KEY": "test-only"}
        ):
            self.assertEqual(invoke(cmd, tmp, time.monotonic() + 10).strip(), b"None")
            self.assertEqual(
                invoke(cmd, tmp, time.monotonic() + 10, extra_env=("AUTOMODSIM_TEST_KEY",)).strip(),
                b"test-only",
            )

    def test_codex_wrapper_contract_without_live_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            for name in ("program.md", "design.py", "history.json", "evidence.json"):
                (workspace / name).write_text("test")
            def editor(command, **kwargs):
                self.assertIn("workspace-write", command)
                self.assertIn("--skip-git-repo-check", command)
                self.assertIn("propose_design(request)", command[-1])
                (workspace / "hypothesis.md").write_text("New hypothesis")
                return subprocess.CompletedProcess(command, 0)
            with patch("automodsim.codex_editor.Path.cwd", return_value=workspace), patch(
                "automodsim.codex_editor.shutil.which", return_value="/mock/codex"
            ), patch("automodsim.codex_editor.subprocess.run", side_effect=editor):
                self.assertEqual(main(), 0)

    def test_external_editor_gets_proposal_evidence_and_can_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "run"
            editor = root / "editor.py"
            editor.write_text(
                "import json\nfrom pathlib import Path\n"
                "evidence = json.loads(Path('evidence.json').read_text())\n"
                "assert len(evidence[0]['traces']) == 4\n"
                "assert not Path('final').exists()\n"
                "Path('hypothesis.md').write_text('Evidence-driven test')\n"
                "Path('design.py').write_text('def propose_design(r): return dict(mask=[])')\n"
            )
            initial = root / "initial.py"
            initial.write_text(strategy_source("numerical"))
            result = run(out, iterations=2, budget=1, total=8,
                         agent=[sys.executable, str(editor)], initial=initial)
            self.assertEqual(result["winner"], "exp_000")
            last = json.loads((out / "history.json").read_text())[-1]
            self.assertEqual(last["hypothesis"], "Evidence-driven test")
            self.assertEqual(last["decision"], "discard")
            self.assertEqual((out / "accepted.py").read_text(), initial.read_text())
