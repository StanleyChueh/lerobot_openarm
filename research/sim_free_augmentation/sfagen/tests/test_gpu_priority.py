import os, subprocess, sys, tempfile, time, unittest
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
HOLD = "import sys,time; sys.path.insert(0, %r); from sfagen.gpu_slots import gpu_slot\nwith gpu_slot('sam2'):\n    print('in', flush=True); time.sleep(1.5)" % ROOT


class GpuPriority(unittest.TestCase):
    def test_wait_idle_waits_for_sam2_holder(self):   # S2i
        d = tempfile.mkdtemp(); env = {**os.environ, "SFAGEN_LOCK_DIR": d, "SFAGEN_SAM2_SLOTS": "1", "SFAGEN_SAM2_PRIORITY": "1", "CUDA_VISIBLE_DEVICES": "7"}
        p = subprocess.Popen([sys.executable, "-c", HOLD], env=env, stdout=subprocess.PIPE, text=True)
        self.assertEqual(p.stdout.readline().strip(), "in")
        old = dict(os.environ); os.environ.update(env)
        try:
            sys.path.insert(0, ROOT); from sfagen.gpu_slots import wait_idle
            t = time.time(); waited = wait_idle("sam2"); self.assertGreater(time.time() - t, 0.8); self.assertGreater(waited, 0.8)
            self.assertLess(wait_idle("sam2"), 0.2)                 # idle now
            os.environ["SFAGEN_SAM2_PRIORITY"] = "0"; self.assertEqual(wait_idle("sam2"), 0.0)   # off
        finally:
            os.environ.clear(); os.environ.update(old); p.wait()


if __name__ == "__main__":
    unittest.main()
