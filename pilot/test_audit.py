import unittest
import math
from audit import audit, RED, BLUE, toy, margin, effects


class AuditTests(unittest.TestCase):
    def test_stability(self):
        self.assertAlmostEqual(margin(-1000, -1000, -1000), -math.log(2))

    def test_effects(self):
        r = effects(3, [0, 2], [2, 2], [4, 6], [1, 1])
        self.assertEqual(r, dict(D=2, N=2, A=1, U=4))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            effects(0, [], [], [], [])

    def test_support(self):
        rows = audit(toy, RED)["regions"]
        self.assertAlmostEqual(rows[0]["A"], math.log(36))
        self.assertAlmostEqual(rows[1]["N"], 0)

    def test_counterevidence(self):
        # No and uncertain swap, leaving their sum unchanged.
        result = audit(toy, BLUE)
        self.assertLess(result["original"], 0)
        self.assertAlmostEqual(result["regions"][0]["D"], 0)
