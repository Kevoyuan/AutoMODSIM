from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from toporesearch.engine import run
from toporesearch.fem import evaluate, operators
from toporesearch.problems import CASES, DEV, Problem, SEEDS, mesh, validate
from toporesearch.strategies import next_candidate, sphere_sdf, subtract_sdf


class Physics(unittest.TestCase):
    def test_mesh_and_fields(self):
        for p in CASES.values():
            metrics, f = evaluate(p, p.domain())
            d = len(p.shape)
            self.assertAlmostEqual(
                metrics["volume_mm3"], p.domain().sum() * p.spacing**d
            )
            self.assertAlmostEqual(
                metrics["mass_kg"], metrics["volume_mm3"] * p.density
            )
            self.assertTrue((f["displacement"][f["points"][:, 0] == 0] == 0).all())
            self.assertGreater(metrics["stress_p95_mpa"], 0)
            np.testing.assert_allclose(
                metrics["strain_energy_Nmm"], np.array(metrics["by_load"]) / 2
            )
            expected = np.zeros_like(metrics["reactions_N"])
            for i in range(len(expected)):
                expected[i, i + 1] = p.force
            np.testing.assert_allclose(metrics["reactions_N"], expected, atol=1e-8)

    def test_affine_patch(self):
        for p in CASES.values():
            points, cells, owners = mesh(p.domain(), p.spacing)
            dim = len(p.shape)
            B, D, V = operators(points, cells, p.young, p.poisson)
            linear = np.arange(1, dim + 1) * 0.001
            u = points * linear
            strain = (B @ u[cells].reshape(len(cells), -1, 1))[:, :, 0]
            np.testing.assert_allclose(
                strain[:, :dim], np.broadcast_to(linear, (len(cells), dim)), atol=1e-12
            )
            np.testing.assert_allclose(strain[:, dim:], 0, atol=1e-12)

    def test_refinement(self):
        for name in ("cantilever_2d", "cantilever_3d"):
            p = CASES[name]
            values = []
            for factor in (1, 2, 3):
                refined = replace(
                    p, shape=tuple(n * factor for n in p.shape), spacing=1 / factor
                )
                values.append(evaluate(refined, refined.domain())[0]["compliance"])
            self.assertGreater(values[1], values[0])
            self.assertTrue(0 < values[2] - values[1] < values[1] - values[0])

    def test_refined_evaluate_preserves_shape_and_energy(self):
        p = CASES["cantilever_3d"]
        mask = np.array(
            next_candidate(
                dict(step=0, seed=11, domain=p.domain(), pads=p.pads(), target=150, best=None),
                "numerical",
            )["mask"]
        )
        refined = replace(p, shape=tuple(n * 2 for n in p.shape), spacing=p.spacing / 2)
        expected, _ = evaluate(refined, np.repeat(np.repeat(np.repeat(mask, 2, 0), 2, 1), 2, 2))
        metrics, fields = evaluate(p, mask, refinement=2)
        self.assertAlmostEqual(metrics["compliance"], expected["compliance"], places=10)
        self.assertAlmostEqual(metrics["volume_mm3"], expected["volume_mm3"], places=10)
        self.assertEqual(metrics["refinement"], 2)
        self.assertEqual(fields["mask"].shape, p.shape)
        self.assertEqual(fields["cell_energy"].shape, p.shape)
        self.assertAlmostEqual(
            float(fields["cell_energy"].sum()),
            float(np.mean(metrics["strain_energy_Nmm"])),
            places=8,
        )

    def test_invalid(self):
        p = CASES["cantilever_3d"]
        for index in (0, 3):
            mask = p.domain()
            mask[index] = False
            with self.assertRaises(ValueError):
                validate(p, mask)
        with self.assertRaises(ValueError):
            operators(np.zeros((4, 3)), np.array([[0, 1, 2, 3]]), 1, 0.3)
        with self.assertRaises(ValueError):
            Problem("bad_axes", (16, 6), load_axes=(2,))
        custom = Problem("custom_biaxial", (6, 4, 4), load_axes=(1, 2))
        metrics, _ = evaluate(custom, custom.domain())
        self.assertEqual(len(metrics["by_load"]), 2)

    def test_sdf_and_generation(self):
        self.assertEqual(sphere_sdf(np.zeros(3), np.zeros(3), 1), -1)
        self.assertEqual(subtract_sdf(-3, -1), 1)
        p = CASES["cantilever_3d"]
        req = dict(
            step=0, seed=11, domain=p.domain(), pads=p.pads(), target=150, best=None
        )
        self.assertEqual(next_candidate(req, "random"), next_candidate(req, "random"))
        mask = np.array(next_candidate(req, "numerical")["mask"])
        self.assertEqual(mask.sum(), 150)
        self.assertTrue(mask[p.pads()].all())


class AlgorithmResearch(unittest.TestCase):
    def test_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "run"
            result = run(dest, iterations=2, budget=2, total=7)
            self.assertEqual(result["fem_calls"], 0)
            self.assertIn("budget", result["stop"])

    def test_agent_rejection_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "run"
            agent = Path(tmp) / "agent.py"
            agent.write_text(
                "from pathlib import Path\n"
                "assert Path('history.json').is_file()\n"
                "Path('hypothesis.md').write_text('Check invalid candidate rejection')\n"
                "Path('design.py').write_text('def propose_design(r): return dict(mask=[])')\n"
            )
            init = Path(tmp) / "start.py"
            init.write_text(
                'from toporesearch.strategies import next_candidate\ndef propose_design(r): return next_candidate(r,"numerical")'
            )
            result = run(
                dest,
                iterations=2,
                budget=1,
                total=2 * len(DEV) * len(SEEDS),
                agent=[sys.executable, str(agent)],
                initial=init,
            )
            self.assertEqual(result["winner"], "exp_000")
            self.assertEqual((dest / "accepted.py").read_text(), init.read_text())
            last = json.loads((dest / "history.json").read_text())[-1]
            self.assertEqual(last["decision"], "discard")
            self.assertIn("invalid", last["hypothesis"])
            self.assertEqual(last["fem_calls"], 0)

    def test_integrity(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch(
                "toporesearch.engine.fingerprints", side_effect=[{"a": "1"}, {"a": "2"}]
            ),
        ):
            result = run(Path(tmp) / "run", iterations=1, budget=1, total=len(DEV) * len(SEEDS))
            self.assertEqual(result["stop"], "protected evaluator changed")
            self.assertIsNone(result["winner"])
