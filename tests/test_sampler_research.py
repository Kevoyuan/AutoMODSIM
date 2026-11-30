"""Model-free tests of the control grammar and actual soft FE sensitivity."""
import unittest
from automodsim.sampler_research import Policy, parse_response, source_digest, BASELINES


class SamplerPolicyTests(unittest.TestCase):
    def test_baseline_linear_matches_previous_sampler(self):
        p=Policy(BASELINES["linear"])
        for i in range(1,6):
            self.assertAlmostEqual(p.strength(i/5,0.65,0.65,3,0.1)[0],0.05*i/5)
            self.assertEqual(p.penalty(i/5,0.65,0.65,3)[0],30)

    def test_formula_response_and_physical_state(self):
        h,spec=parse_response("HYPOTHESIS: correct more when material exceeds cap.\n"
            "STRENGTH: 0.02 + abs(fraction-target)*0.1\n"
            "PENALTY: 20 + 10*progress")
        p=Policy(spec)
        self.assertIn("material",h)
        self.assertGreater(p.strength(.5,.8,.65,2,.1)[0],p.strength(.5,.65,.65,2,.1)[0])
        self.assertEqual(p.penalty(.5,.65,.65,2)[0],25)
        self.assertEqual(source_digest(p.spec),source_digest(Policy(spec).spec))

    def test_bounds_and_invalid_formula(self):
        p=Policy(dict(strength="10*progress",penalty="-2"))
        self.assertEqual(p.strength(1,.7,.65,1,.1),(.1,10.))
        self.assertEqual(p.penalty(1,.7,.65,1),(0.,-2.))
        for bad in ("__import__('os')","ratio.__class__","missing+progress","nan"):
            with self.subTest(bad=bad),self.assertRaises((ValueError,SyntaxError)):
                Policy(dict(strength=bad,penalty="30"))
        with self.assertRaises(ZeroDivisionError):
            Policy(dict(strength="1/(fraction-target)",penalty="30")).strength(1,.65,.65,1,.1)

    def test_actual_previous_single_line_response(self):
        # Recorded rejected live response; regression only, not a fallback.
        h,spec=parse_response("HYPOTHESIS: Soft FEM per step; STRENGTH: 0.03 * progress; PENALTY: 30.0")
        self.assertEqual(h,"Soft FEM per step")
        self.assertAlmostEqual(Policy(spec).strength(1,.65,.65,2,.1)[0],.03)

    def test_missing_or_duplicate_fields(self):
        for raw in ("HYPOTHESIS: x\nSTRENGTH: progress",
                    "HYPOTHESIS: x\nSTRENGTH: progress\nSTRENGTH: 0.05\nPENALTY: 30"):
            with self.assertRaises(ValueError):
                parse_response(raw)
