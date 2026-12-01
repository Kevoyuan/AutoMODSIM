import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from toporesearch.cli import main
from toporesearch.engine import fingerprints,save

class CLIStatusTests(unittest.TestCase):
    def invoke(self,*args):
        buf=io.StringIO()
        with patch.object(sys,"argv",["toporesearch",*map(str,args)]),contextlib.redirect_stdout(buf):
            code=main()
        return code,json.loads(buf.getvalue())

    def test_generate_missing_candidate_and_success(self):
        with tempfile.TemporaryDirectory() as t:
            for best,expected in ((None,1),({"score":.25},0)):
                out=Path(t)/str(expected)
                def proposal(*args):
                    args[4].mkdir()
                    return best,[{"fem_calls":1}]
                with patch("toporesearch.cli.episode",side_effect=proposal):
                    code,row=self.invoke("generate","--out",out)
                self.assertEqual(code,expected)
                self.assertEqual(row["status"],"failed" if expected else "complete")
                self.assertEqual(json.loads((out/"summary.json").read_text()),row)

    def test_timeout_keeps_actual_partial_evidence(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)/"out"
            def proposal(*args):
                folder=args[4];folder.mkdir()
                save(folder/"trace.json",[{"fem_calls":1},{"fem_calls":0,"error":"timeout"}])
                save(folder/"best.json",{"compliance":.5})
                raise subprocess.TimeoutExpired("worker",1)
            with patch("toporesearch.cli.episode",side_effect=proposal):
                code,row=self.invoke("generate","--out",out)
            self.assertEqual(code,1)
            self.assertEqual(row["status"],"partial")
            self.assertEqual(row["fem_calls"],1)
            self.assertEqual(row["compliance"],.5)
            self.assertTrue(row["error"])

    def test_compare_incomplete_returns_nonzero(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)/"comparison"
            out.mkdir()
            rows=[dict(score=1.,completed=1,episodes=1,feasible_episodes=1),
                  dict(score=None,completed=0,episodes=1,feasible_episodes=0)]
            with patch("toporesearch.comparison.compare",return_value=rows):
                code,result=self.invoke("compare","--out",out)
            self.assertEqual(code,1)
            self.assertEqual(result,rows)
            self.assertEqual(json.loads((out/"cli_status.json").read_text())["status"],"partial")

    def test_validate_incomplete_is_failure(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t)
            source="def propose_design(request): return {}"
            (out/"accepted.py").write_text(source)
            (out/"exp_000").mkdir()
            save(out/"config.json",dict(protected_sha256=fingerprints(),candidates_per_case=1))
            save(out/"summary.json",{"winner":"exp_000","status":"complete"})
            save(out/"exp_000"/"metrics.json",{"source_sha256":hashlib.sha256(source.encode()).hexdigest()})
            def proposal(*args):
                args[4].mkdir()
                return None,[{"fem_calls":0}]
            with patch("toporesearch.cli.episode",side_effect=proposal):
                code,rows=self.invoke("validate","--out",out)
            self.assertEqual(code,1)
            self.assertTrue(all(r["status"]=="failed" for r in rows))
            self.assertTrue((out/"final"/"summary.json").exists())

    def test_research_and_demo_partial_incumbent_exit_nonzero(self):
        for command in ("research", "demo"):
            with self.subTest(command=command), tempfile.TemporaryDirectory() as t:
                result = dict(winner="exp_000", fem_calls=5, stop="TimeoutError deadline", status="partial")
                with patch("toporesearch.cli.run", return_value=result):
                    code, row = self.invoke(command, "--out", Path(t)/"out")
                self.assertEqual(code, 1)
                self.assertEqual(row, result)

    def test_dispatch_subcommands_and_replay(self):
        from toporesearch.cli import DISPATCH
        from toporesearch.problems import CASES
        import numpy as np

        self.assertEqual(set(DISPATCH), {"simp", "api-editor", "codex-editor", "exchange-editor"})
        buf = io.StringIO()
        with patch.object(sys, "argv", ["toporesearch", "simp", "--help"]), contextlib.redirect_stdout(buf):
            with self.assertRaises(SystemExit) as ctx:
                main()
        self.assertEqual(ctx.exception.code, 0)
        self.assertIn("toporesearch simp", buf.getvalue())

        with tempfile.TemporaryDirectory() as t:
            with patch("toporesearch.codex_editor.Path.cwd", return_value=Path(t)), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(["codex-editor"]), 2)
            npz = Path(t) / "solid.npz"
            np.savez_compressed(npz, mask=CASES["cantilever_2d"].domain())
            code, metrics = self.invoke("replay", "cantilever_2d", npz)
            self.assertEqual(code, 0)
            self.assertGreater(metrics["compliance"], 0)
