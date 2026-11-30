"""Orchestration and config checks, with an actual lightweight numerical run."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from automodsim.pipeline import load_config,run_config,Session,SCHEMA


class PipelineTests(unittest.TestCase):
    def config(self,root,**kw):
        p=root/"config.json"
        p.write_text(json.dumps(dict(schema=SCHEMA,profile="numerical",**kw)))
        return p

    def test_strict_schema_budget_seed_and_agent(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            for options in (dict(typo=True),dict(heldout_seeds=[11]),dict(budget=True),
                            dict(heldout_proposal_cap=1),dict(agent="coding"),
                            dict(agent_env=["TOKEN"]),dict(report_html="false")):
                with self.subTest(options=options),self.assertRaises(ValueError):
                    load_config(self.config(root,**options))
            p=root/"duplicate.json"
            p.write_text('{"schema":"automodsim.research.v1","profile":"numerical","budget":2,"budget":3}')
            with self.assertRaisesRegex(ValueError,"duplicate"):
                load_config(p)

    def test_native_disjoint_seed_and_no_implicit_reuse(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            p=root/"native.json"
            for fields in (dict(development_seeds=[11],heldout_seeds=[11]),
                           dict(mode="live",development_run="archived"),
                           dict(guide_calls=99)):
                p.write_text(json.dumps(dict(schema=SCHEMA,profile="native-3d",**fields)))
                with self.assertRaises(ValueError):
                    load_config(p)

    def test_stage_failure_retained(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            s=Session(root,dict(stages=[]))
            with self.assertRaises(ZeroDivisionError):
                s.stage("error",lambda:1/0)
            row=json.loads((root/"pipeline.json").read_text())["stages"][0]
            self.assertEqual(row["status"],"failed")
            self.assertIn("ZeroDivisionError",row["error"])

    def test_real_numerical_research_and_heldout(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)
            cfg=self.config(root,iterations=1,budget=5,fem_budget=20,
                            heldout_budget=1,heldout_proposal_cap=8,heldout_seeds=[47])
            out=root/"run"
            result=run_config(cfg,out)
            self.assertEqual(result["status"],"complete",result)
            self.assertEqual([x["name"] for x in result["stages"]],["development","heldout"])
            self.assertIsNotNone(result["development"]["winner"])
            self.assertTrue(all(r["fem_calls"]==4 for r in result["heldout"]))
            self.assertTrue((out/"development"/"accepted.py").is_file())
            with self.assertRaises(FileExistsError):
                run_config(cfg,out)

    def test_partial_development_blocks_heldout(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            cfg = self.config(root)
            partial = dict(winner="exp_000", fem_calls=5, stop="TimeoutError deadline", status="partial")
            with patch("automodsim.engine.run", return_value=partial), patch("automodsim.comparison.compare") as compare:
                result = run_config(cfg, root/"run")
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["development"], partial)
            compare.assert_not_called()
