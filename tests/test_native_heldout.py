import unittest

from automodsim.native_heldout import summarize,validate_heldout,digest
from automodsim.native_research import BASELINES,policy


class NativeHeldoutTests(unittest.TestCase):
    def test_seed_and_checkpoint_isolation(self):
        record=dict(development_seeds=[11],generation_settings={"steps":8},provenance={"revision":"pinned"})
        good=dict(seed=47,settings={"steps":8},provenance={"revision":"pinned"})
        self.assertEqual(validate_heldout(record,[good]),[47])
        for bad in ([dict(good,seed=11)],[good,good],[dict(good,settings={"steps":9})],
                    [dict(good,provenance={"revision":"other"})]):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                validate_heldout(record,bad)

    def test_incomplete_or_duplicate_seed_has_no_score(self):
        entries=[dict(id="exp_000",method="guided",development_score=.03,development_winner=True)]
        row=dict(id="exp_000",seed=47,complete=True,fem_calls=2,compliance=.05)
        for rows in ([row],[row,row],[row,dict(row,seed=83,fem_calls=1)]):
            self.assertIsNone(summarize(rows,entries,[47,83],2)[0]["heldout_score"])
        result=summarize([row,dict(row,seed=83,compliance=.07)],entries,[47,83],2)[0]
        self.assertAlmostEqual(result["heldout_score"],.06)
        self.assertTrue(result["development_winner"])

    def test_policy_hash_stable(self):
        spec=policy(BASELINES["guided"])
        self.assertEqual(digest(spec),digest(dict(reversed(list(spec.items())))))
        self.assertNotEqual(digest(spec),digest(policy(BASELINES["random"])))
