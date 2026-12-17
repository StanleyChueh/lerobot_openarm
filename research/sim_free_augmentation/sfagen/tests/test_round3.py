"""Round 3 speed: M6 blocking encoder feed keeps every frame in order with a tiny queue; M4 RAM reader returns sane numbers."""
import queue, threading, time, types, unittest
import numpy as np


class T(unittest.TestCase):
    def test_blocking_feed_never_drops(self):
        from sfagen.build import _blocking_feed
        from lerobot.datasets import video_utils as vu
        _blocking_feed()
        got, q = [], queue.Queue(maxsize=1)
        def consume():                       # slow encoder: LeRobot's own feed would drop after 0.1 s
            while True:
                x = q.get()
                if x is None:
                    return
                time.sleep(0.15); got.append(int(x[0, 0, 0]))
        th = threading.Thread(target=consume, daemon=True); th.start()
        enc = types.SimpleNamespace(_episode_active=True, _frame_queues={"k": q}, _threads={"k": th}, _dropped_frames={}, _result_queues={})
        for i in range(6):
            vu.StreamingVideoEncoder.feed_frame(enc, "k", np.full((2, 2, 3), i, np.uint8))
        q.put(None, timeout=5); th.join(5)
        self.assertEqual(got, list(range(6)))

    def test_job_mem(self):
        from sfagen.fast import _job_mem
        used, cap = _job_mem()
        self.assertTrue(0 < used < cap)


if __name__ == "__main__":
    unittest.main()
