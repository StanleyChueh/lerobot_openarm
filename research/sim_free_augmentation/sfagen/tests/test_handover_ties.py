import unittest
from sfagen.autoconfig import task_structure


class FakeRobot:
    def __init__(self, ev): self.ev = ev
    def gripper_events(self, A): return self.ev[A]


class HandoverTies(unittest.TestCase):
    """F1: a release on the same frame as the other hand's grasp is a hand-over only with ties_close_first."""
    ev = {"tie": {"R": {"closes": [80], "opens": [155]}, "L": {"closes": [155], "opens": []}},
          "late": {"R": {"closes": [80], "opens": [157]}, "L": {"closes": [155], "opens": []}},
          "two": {"R": {"closes": [80], "opens": [120]}, "L": {"closes": [155], "opens": []}}}

    def run_(self, key, flag):
        return task_structure(FakeRobot(self.ev), {0: key}, ties_close_first=flag)[0]

    def test_tie(self):
        self.assertEqual(self.run_("tie", False), (("R", 0), ("L", 0)))   # old behaviour: second object
        self.assertEqual(self.run_("tie", True), (("R", 0),))             # F1: same object

    def test_unchanged_cases(self):
        for flag in (False, True):
            self.assertEqual(self.run_("late", flag), (("R", 0),))         # release after the grasp: hand-over either way
            self.assertEqual(self.run_("two", flag), (("R", 0), ("L", 0))) # release well before: two objects either way


if __name__ == "__main__":
    unittest.main()
