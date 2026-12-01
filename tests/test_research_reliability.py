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

from toporesearch.codex_editor import main
from toporesearch.engine import episode, invoke, run, strategy_source
from toporesearch.fem import evaluate
from toporesearch.problems import CASES, DEV, SEEDS


class ReliabilityTests(unittest.TestCase):
    def test_singular_system_is_a_candidate_failure(self):
        p = CASES["cantilever_3d"]
        with patch("toporesearch.fem.spsolve", side_effect=MatrixRankWarning("singular")):
            with self.assertRaisesRegex(ArithmeticError, "singular stiffness"):
                evaluate(p, p.domain())

    def test_failed_solver_preserves_trace_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "episode"
            with patch("toporesearch.engine.evaluate", side_effect=ArithmeticError("singular")):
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
            with patch("toporesearch.engine.evaluate", side_effect=TimeoutError("deadline")):
                with self.assertRaises(TimeoutError):
                    episode(
                        CASES["cantilever_3d"], 11, 1, strategy_source("numerical"),
                        out, time.monotonic() + 30,
                    )
            row = json.loads((out / "trace.json").read_text())[0]
            self.assertEqual(row["fem_calls"], 1)
            self.assertIn("deadline", row["error"])

    def test_explicit_environment_forwarding(self):
        cmd = [sys.executable, "-c", "import os; print(os.getenv('TOPORESEARCH_TEST_KEY'))"]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, {"TOPORESEARCH_TEST_KEY": "test-only"}
        ):
            self.assertEqual(invoke(cmd, tmp, time.monotonic() + 10).strip(), b"None")
            self.assertEqual(
                invoke(cmd, tmp, time.monotonic() + 10, extra_env=("TOPORESEARCH_TEST_KEY",)).strip(),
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
                self.assertIn("gpt-6.2-sol", command)
                self.assertIn('model_reasoning_effort="medium"', command)
                self.assertIn("propose_design(request)", command[-1])
                (workspace / "hypothesis.md").write_text("New hypothesis")
                return subprocess.CompletedProcess(command, 0)
            with patch("toporesearch.codex_editor.Path.cwd", return_value=workspace), patch(
                "toporesearch.codex_editor.shutil.which", return_value="/mock/codex"
            ), patch("toporesearch.codex_editor.subprocess.run", side_effect=editor):
                self.assertEqual(main([]), 0)

    def test_exchange_editor_roundtrip(self):
        import threading
        from toporesearch.exchange_editor import main as exchange_main

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            workspace = root / "work"
            exchange = root / "exchange"
            workspace.mkdir()
            for name in ("program.md", "design.py", "history.json", "evidence.json"):
                (workspace / name).write_text("initial")

            def responder():
                ready = exchange / "round_001" / "ready.json"
                deadline = time.monotonic() + 5.0
                while not ready.is_file() and time.monotonic() < deadline:
                    time.sleep(0.02)
                rdir = ready.parent
                (rdir / "design.py").write_text("def propose_design(r): return {'mask': []}\n")
                (rdir / "hypothesis.md").write_text("Exchange hypothesis\n")
                (rdir / "done.json").write_text("{}\n")

            worker = threading.Thread(target=responder, daemon=True)
            worker.start()
            with patch("toporesearch.exchange_editor.Path.cwd", return_value=workspace):
                code = exchange_main(["--exchange", str(exchange), "--timeout", "5", "--poll", "0.02"])
            worker.join(timeout=2)
            self.assertEqual(code, 0)
            self.assertIn("propose_design", (workspace / "design.py").read_text())
            self.assertEqual((workspace / "hypothesis.md").read_text().strip(), "Exchange hypothesis")

    def test_external_editor_gets_proposal_evidence_and_can_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "run"
            per_round = len(DEV) * len(SEEDS)
            editor = root / "editor.py"
            editor.write_text(
                "import json\nfrom pathlib import Path\n"
                "evidence = json.loads(Path('evidence.json').read_text())\n"
                f"assert len(evidence[0]['traces']) == {per_round}\n"
                "assert not Path('final').exists()\n"
                "Path('hypothesis.md').write_text('Evidence-driven test')\n"
                "Path('design.py').write_text('def propose_design(r): return dict(mask=[])')\n"
            )
            initial = root / "initial.py"
            initial.write_text(strategy_source("numerical"))
            result = run(out, iterations=2, budget=1, total=2 * per_round,
                         agent=[sys.executable, str(editor)], initial=initial)
            self.assertEqual(result["winner"], "exp_000")
            last = json.loads((out / "history.json").read_text())[-1]
            self.assertEqual(last["hypothesis"], "Evidence-driven test")
            self.assertEqual(last["decision"], "discard")
            self.assertEqual((out / "accepted.py").read_text(), initial.read_text())

    def test_controller_stops_after_incumbent_on_timeout(self):
        for exception in (TimeoutError("FEM deadline"), subprocess.TimeoutExpired("worker", 1)):
            with self.subTest(exception=type(exception).__name__), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "run"
                initial = Path(tmp) / "design.py"
                initial.write_text(strategy_source("numerical"))
                per_round = len(DEV) * len(SEEDS)
                calls = 0

                def measured(problem, seed, budget, source, folder, deadline):
                    nonlocal calls
                    calls += 1
                    folder.mkdir()
                    trace = [dict(fem_calls=1, feasible=calls <= per_round)]
                    (folder / "trace.json").write_text(json.dumps(trace))
                    if calls > per_round:
                        raise exception
                    return {"score": 0.1}, trace

                with patch("toporesearch.engine.episode", side_effect=measured):
                    result = run(out, iterations=3, budget=1, total=3 * per_round, initial=initial)
                self.assertEqual(calls, per_round + 1)
                self.assertEqual(result["winner"], "exp_000")
                self.assertEqual(result["status"], "partial")
                self.assertEqual(result["fem_calls"], per_round + 1)
                self.assertEqual((out / "accepted.py").read_text(), initial.read_text())
                history = json.loads((out / "history.json").read_text())
                self.assertEqual(history[-1]["decision"], "discard")
                self.assertEqual(history[-1]["fem_calls"], 1)
                self.assertEqual(len(history), 2)

    def test_integrity_violation_after_incumbent_is_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            per_round = len(DEV) * len(SEEDS)

            def measured(problem, seed, budget, source, folder, deadline):
                folder.mkdir()
                trace = [dict(fem_calls=1, feasible=True)]
                (folder / "trace.json").write_text(json.dumps(trace))
                return {"score": 0.1}, trace

            with patch("toporesearch.engine.episode", side_effect=measured), patch(
                "toporesearch.engine.fingerprints", side_effect=[{"a":"1"}, {"a":"1"}, {"a":"2"}]
            ):
                result = run(out, iterations=3, budget=1, total=3 * per_round)
            self.assertEqual(result["winner"], "exp_000")
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["stop"], "protected evaluator changed")
            self.assertEqual(result["fem_calls"], 2 * per_round)
