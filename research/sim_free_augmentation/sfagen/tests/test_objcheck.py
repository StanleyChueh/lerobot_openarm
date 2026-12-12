import unittest, numpy as np
from sfagen.objcheck import overhang_points


class TestOverhang(unittest.TestCase):
    def test_rule(self):
        n_obj = np.array([0, 0, 3, 1, 0]); n_emp = np.array([0, 2, 2, 1, 5])
        # never seen -> object; seen empty twice, never object -> overhang; tie/majority object -> object; one empty -> object
        self.assertEqual(overhang_points(n_obj, n_emp).tolist(), [False, True, False, False, True])


if __name__ == "__main__":
    unittest.main()
