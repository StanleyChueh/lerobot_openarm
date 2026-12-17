"""V2: scan_camera_parallel == scan_camera (pts, black frames, counts, min, squared errors vs the rendered reference) on 2 files."""
import tempfile, unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import av, numpy as np


class T(unittest.TestCase):
    def test_same_as_sequential(self):
        from sfagen.verify import scan_camera, scan_camera_parallel
        rng = np.random.default_rng(0); frames = rng.integers(0, 255, (12, 32, 32, 3), dtype=np.uint8); frames[3] = 0
        with tempfile.TemporaryDirectory() as d:
            for i, (a, b) in enumerate(((0, 7), (7, 12))):
                p = Path(d) / f"videos/cam/chunk-000/file-{i:03d}.mp4"; p.parent.mkdir(parents=True, exist_ok=True)
                with av.open(str(p), "w") as c:
                    s = c.add_stream("libx264", rate=30); s.width = s.height = 32; s.pix_fmt = "yuv420p"
                    for f in frames[a:b]:
                        c.mux(s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")))
                    c.mux(s.encode())
            seq = scan_camera(d, "cam", iter(frames))
            with ThreadPoolExecutor(4) as pool:
                par = scan_camera_parallel(d, "cam", pool, lambda n: frames[n], lambda: iter(frames))
        self.assertEqual((seq["decoded"], seq["min_max"], seq["se"]), (par["decoded"], par["min_max"], par["se"]))
        self.assertEqual(list(seq["pts"]), list(par["pts"]))
        for k in seq["pts"]:
            np.testing.assert_array_equal(seq["pts"][k][0], par["pts"][k][0]); self.assertEqual(seq["pts"][k][1], par["pts"][k][1])


if __name__ == "__main__":
    unittest.main()
