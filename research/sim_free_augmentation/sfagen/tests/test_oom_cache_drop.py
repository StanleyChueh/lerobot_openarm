"""M3: a CUDA OOM calls on_oom (drop recomputable caches) and reruns the same call; other errors propagate unchanged."""
import os, sys, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from sfagen import fast
fast.time.sleep = lambda s: None   # no pauses in the test


class OomRetry(unittest.TestCase):
    def test_retry_after_drop(self):
        calls, drops = [], []
        def fn():
            calls.append(1)
            if len(calls) < 3:
                raise torch.OutOfMemoryError("fake")
            return "ok"
        self.assertEqual(fast._oom_retry(fn, 0, "t", on_oom=lambda: drops.append(1)), "ok")
        self.assertEqual((len(calls), len(drops)), (3, 2))

    def test_other_errors_raise(self):
        def fn():
            raise ValueError("not memory")
        with self.assertRaises(ValueError):
            fast._oom_retry(fn, 0, "t", on_oom=lambda: None)

    def test_gives_up(self):
        def fn():
            raise torch.OutOfMemoryError("fake")
        with self.assertRaises(torch.OutOfMemoryError):
            fast._oom_retry(fn, 0, "t", tries=2, on_oom=lambda: None)


if __name__ == "__main__":
    unittest.main()
