"""Campaign protocol tests; scripted editor is NOT a live LLM."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from automodsim import campaign, engine
from automodsim.comparison import frozen_source


class CampaignTests(unittest.TestCase):
    def create(self, root, total=12, iterations=3):
        editor = root/"editor.py"
        editor.write_text(
            "import json\nfrom pathlib import Path\n"
            "h=json.loads(Path('history.json').read_text())\n"
            "assert h and json.loads(Path('evidence.json').read_text())\n"
            "assert not Path('final').exists()\n"
            "Path('hypothesis.md').write_text('Test a new source revision')\n"
            "p=Path('design.py');p.write_text(p.read_text()+'\\n# scripted revision '+str(len(h))+'\\n')\n")
        out = root/"campaign"
        campaign.initialize(out,budget=1,total=total,iterations=iterations,
                            experiment_seconds=60,agent=[sys.executable,str(editor)])
        return out

    def test_real_fem_pause_resume_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=self.create(Path(tmp))
            first,code=campaign.advance(out,session_experiments=1)
            self.assertEqual(code,0)
            self.assertEqual(first["winner"],"exp_000")
            self.assertEqual(first["status"],"paused")
            with self.assertRaisesRegex(ValueError,"no complete"):
                frozen_source(out)
            second,code=campaign.advance(out,session_experiments=1)
            self.assertEqual(code,0)
            self.assertEqual(second["completed_external"],1)
            self.assertEqual(second["experiments"],2)
            self.assertEqual(second["fem_calls"],8)
            self.assertEqual(second["budget_charge"],8)
            history=json.loads((out/"history.json").read_text())
            self.assertEqual(history[1]["parent"],"exp_000")
            self.assertEqual(history[1]["decision"],"discard")
            self.assertIn("scripted revision", (out/"exp_001"/"design.py").read_text())
            final,code=campaign.advance(out,seal=True)
            self.assertEqual(code,0)
            self.assertEqual(final["status"],"complete")
            self.assertEqual(frozen_source(out),(out/"accepted.py").read_text())
            with self.assertRaisesRegex(ValueError,"sealed"):
                campaign.advance(out)

    def test_crash_recovery_reserves_uncertain_fem(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=self.create(Path(tmp),total=8,iterations=4)
            campaign.advance(out,session_experiments=1)
            def crash(problem,seed,budget,source,folder,deadline):
                folder.mkdir()
                engine.save(folder/"trace.json",[dict(fem_calls=1,feasible=False)])
                raise SystemExit(99)
            with patch("automodsim.engine.episode",side_effect=crash):
                with self.assertRaises(SystemExit):
                    campaign.advance(out,session_experiments=1)
            state=json.loads((out/"campaign.json").read_text())
            self.assertEqual(state["pending"]["reserved"],4)
            result,code=campaign.advance(out,session_experiments=2)
            self.assertEqual(code,0)
            self.assertEqual(result["winner"],"exp_000")
            self.assertEqual(result["fem_calls"],5)
            self.assertEqual(result["budget_charge"],8)
            self.assertEqual(result["uncertain_fem_budget"],3)
            self.assertEqual(result["experiments"],2)
            self.assertEqual(result["remaining_fem_budget"],0)
            self.assertEqual(result["stop"],"insufficient FEM budget for full suite")
            with self.assertRaisesRegex(ValueError,"fully evaluated external"):
                campaign.advance(out,seal=True)

    def test_changed_evidence_refuses_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=self.create(Path(tmp))
            campaign.advance(out,session_experiments=1)
            trace=next((out/"exp_000").glob("*/trace.json"))
            trace.write_text("[]")
            with self.assertRaisesRegex(ValueError,"evidence changed"):
                campaign.advance(out)

    def test_exclusive_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=self.create(Path(tmp))
            with campaign.locked(out):
                with self.assertRaisesRegex(ValueError,"active writer"):
                    campaign.advance(out)

    def test_frozen_protection_refuses_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=self.create(Path(tmp))
            with patch("automodsim.campaign.protection",return_value={"changed":True}):
                with self.assertRaisesRegex(ValueError,"evaluator or environment"):
                    campaign.advance(out)

    def test_frozen_configuration_and_program_refuse_resume(self):
        for key in ("budget", "program", "initial"):
            with self.subTest(key=key), tempfile.TemporaryDirectory() as tmp:
                out = self.create(Path(tmp))
                state = campaign.read(out/"campaign.json")
                if key=="budget":
                    state["config"]["total_fem_budget"] += 4
                else:
                    state[key] += "\nchanged"
                engine.save(out/"campaign.json", state)
                with self.assertRaisesRegex(ValueError,"specification changed"):
                    campaign.advance(out)

    def test_interruption_after_metrics_before_ledger_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=self.create(Path(tmp),total=8,iterations=2)
            campaign.advance(out,session_experiments=1)
            real_save=engine.save
            def fail(path,obj):
                if path == out/"campaign.json" and obj["pending"] is None:
                    raise SystemExit(99)
                real_save(path,obj)
            with patch("automodsim.engine.save",side_effect=fail):
                with self.assertRaises(SystemExit):
                    campaign.advance(out,session_experiments=1)
            original=campaign.read(out/"exp_001"/"metrics.json")
            self.assertIsNotNone(original["score"])
            result,code=campaign.advance(out,session_experiments=1)
            self.assertEqual(code,0)
            self.assertEqual(result["winner"],"exp_000")
            self.assertEqual(result["fem_calls"],8)
            self.assertEqual(result["budget_charge"],8)
            self.assertEqual(result["completed_external"],0)
            self.assertEqual(campaign.read(out/"exp_001"/"uncommitted-metrics.json"),original)
            recovered=campaign.read(out/"exp_001"/"metrics.json")
            self.assertIsNone(recovered["score"])
            self.assertEqual(recovered["decision"],"discard")
