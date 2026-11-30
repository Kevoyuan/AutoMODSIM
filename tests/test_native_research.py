"""Numerical fixtures verify research contracts, not actual LLM inference."""
import tempfile
import json
import subprocess
from unittest.mock import patch
from pathlib import Path
import time
import unittest
import numpy as np

from automodsim.native_3d import PROBLEM
from automodsim.native_research import (BASELINES, make_candidate, policy,
    callable_formula, select, episode, parse_response, parse_swap_response,
    RANK_NAMES, behavior_signature, prompt_for, swap_material)


def candidates():
    return [make_candidate(k,np.random.default_rng(i).random(PROBLEM.shape))
        for i,k in enumerate(("unguided","guided","random"))]


class NativeResearchTests(unittest.TestCase):
    def test_reference_selectors(self):
        for kind in ("random","unguided","guided"):
            rule=callable_formula(policy(BASELINES[kind])["rank"],RANK_NAMES)
            self.assertEqual(select(candidates(),rule)["kind"],kind)

    def test_semicolon_format_and_unsafe_formula(self):
        h,p=parse_response("HYPOTHESIS: use both loads; RANK: proxy/(min_width+0.01); SWAP: remove_energy-add_energy+0.1*distance")
        self.assertIn("loads",h)
        self.assertIn("min_width",p["rank"])
        with self.assertRaises((ValueError,SyntaxError)):
            parse_response("HYPOTHESIS: unsafe; RANK: proxy.__class__; SWAP: remove_energy")

    def test_archived_failure_normalizes_to_existing_policy(self):
        raw=("HYPOTHESIS: The proposed methods aim to minimize the independent mean 3D FEM "
             "compliance by selecting one candidate, swapping one occupied cell for an empty cell, "
             "while maintaining volume and connectivity.\n\n"
             "RANK: rank = 1 - guided\n\nSWAP: swap = remove_energy - add_energy")
        _,spec=parse_response(raw)
        self.assertEqual(spec,policy(BASELINES["guided"]))
        for bad in ("rank = proxy; x = 1", "x = proxy", "rank == proxy"):
            with self.assertRaises((ValueError,SyntaxError)):
                parse_response("HYPOTHESIS: test\nRANK: "+bad+"\nSWAP: remove_energy")

    def test_behavior_identity_is_distinct_from_formula_identity(self):
        row=dict(complete=True,cases=[dict(seed=11,observations=[
            dict(mask_sha256="a"),dict(mask_sha256="b")])])
        self.assertEqual(behavior_signature(row),behavior_signature(dict(row,policy="new formula")))
        self.assertIsNone(behavior_signature(dict(row,complete=False)))

    def test_prompt_retains_rejection_feedback(self):
        p=prompt_for([dict(method="external",score=None,decision="discard",policy=None,
                           error="duplicate policy",cases=[])],policy(BASELINES["guided"]))
        self.assertIn("duplicate policy",p)
        self.assertIn("distance",p)

    def test_focused_live_swap_contract(self):
        fixed=policy(BASELINES["guided"])["rank"]
        _,spec=parse_swap_response("HYPOTHESIS: Penalize crowded sections; SWAP: remove_energy * min_width - add_energy * roughness",fixed)
        self.assertEqual(spec["rank"],fixed)
        with self.assertRaisesRegex(ValueError,"geometry feature"):
            parse_swap_response("HYPOTHESIS: copied\nSWAP: remove_energy - add_energy",fixed)
        with self.assertRaises(ValueError):
            parse_swap_response("HYPOTHESIS: invalid\nSWAP: add_energy * unknown",fixed)
        with tempfile.TemporaryDirectory() as tmp:
            result=episode(candidates(),spec,Path(tmp)/"focused",time.monotonic()+30)
            self.assertTrue(result["complete"])
            self.assertEqual(result["fem_calls"],2)

    def test_width_features_are_measured_before_swap(self):
        mask=candidates()[1]["mask"]
        widths=mask.mean(axis=(1,2))
        calls=[]
        def formula(re,ae,rx,ax,d,mw,rough,rw,aw):
            calls.append((rx,ax,mw,rough,rw,aw))
            return re-ae+d
        changed,_=swap_material(mask,np.ones(mask.shape),formula)
        self.assertEqual(changed.sum(),mask.sum())
        for rx,ax,mw,rough,rw,aw in calls:
            self.assertAlmostEqual(mw,widths[1:-1].min())
            self.assertAlmostEqual(rough,np.abs(np.diff(widths)).mean())
            self.assertAlmostEqual(rw,widths[round(rx*len(widths))])
            self.assertAlmostEqual(aw,widths[round(ax*len(widths))])

    def test_actual_equal_budget_three_dimensional_refinement(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"episode"
            result=episode(candidates(),policy(BASELINES["guided"]),folder,time.monotonic()+30)
            self.assertTrue(result["complete"])
            self.assertEqual(result["fem_calls"],2)
            self.assertEqual(len(result["best"]["by_load"]),2)
            with np.load(folder/"step_0.npz",allow_pickle=False) as a, np.load(folder/"step_1.npz",allow_pickle=False) as b:
                self.assertEqual(a["mask"].shape,PROBLEM.shape)
                self.assertEqual(a["mask"].sum(),b["mask"].sum())
                self.assertEqual(np.count_nonzero(a["mask"]!=b["mask"]),2)
                self.assertTrue(b["mask"][PROBLEM.pads()].all())

    def test_native_episode_preserves_charged_timeout(self):
        from automodsim.fem import evaluate
        for exc in (TimeoutError("FEM deadline"), subprocess.TimeoutExpired("solver", 1)):
            with self.subTest(exc=type(exc).__name__), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)/"episode"
                count = 0

                def measured(problem, mask):
                    nonlocal count
                    count += 1
                    if count == 2:
                        raise exc
                    return evaluate(problem, mask)

                with patch("automodsim.native_research.evaluate", side_effect=measured):
                    result = episode(candidates(), policy(BASELINES["guided"]), folder, time.monotonic()+30)
                self.assertEqual(result["fem_calls"], 2)
                self.assertFalse(result["complete"])
                self.assertTrue(result["timed_out"])
                self.assertIsNotNone(result["best"])
                self.assertEqual(json.loads((folder/"trace.json").read_text()), result["observations"])

    def test_native_research_rejects_deadline_after_completed_live_revision(self):
        from automodsim.native_research import run
        from automodsim.native_heldout import freeze
        from automodsim.engine import save
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"run"
            calls=0

            def load(studies,pool):
                pool.mkdir()
                manifest=[dict(seed=11,entries=[])]
                save(pool/"manifest.json",manifest)
                return {11:[]},manifest

            def measured(candidates,spec,folder,deadline):
                nonlocal calls
                calls+=1
                folder.mkdir()
                timeout=calls==len(BASELINES)+2
                trace=[dict(fem_calls=1,mask_sha256="a"),dict(fem_calls=1,mask_sha256="b")]
                save(folder/"trace.json",trace)
                return dict(best=dict(compliance=1.),fem_calls=2,complete=not timeout,
                            observations=trace,timed_out=timeout)

            responses=[("HYPOTHESIS: test\nSWAP: remove_energy - add_energy + 0.1*distance",{}),
                       ("HYPOTHESIS: test again\nSWAP: remove_energy - add_energy + 0.2*distance",{})]
            with patch("automodsim.native_research.load_studies",side_effect=load), \
                 patch("automodsim.native_research.episode",side_effect=measured), \
                 patch("automodsim.native_research.infer",side_effect=responses):
                result=run([],out,revisions=2)
            self.assertEqual(result["stop"],"deadline")
            self.assertEqual(result["complete_live_revisions"],1)
            self.assertEqual(result["fem_calls"],2*(len(BASELINES)+2))
            self.assertIsNotNone(result["winner"])
            with self.assertRaisesRegex(ValueError,"incomplete"):
                freeze(out,Path(tmp)/"frozen")
