"""Speed P2: source_pair_minima merges per-episode pairs_below_margin minima exactly, caches them, and recomputes nothing on a
second call (stub distances; the real-data equality check is in the speed artifacts, check_p2.py)."""
import tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
import numpy as np

DIST = {0: {"a | b": 0.03, "c | d": 0.2}, 1: {"a | b": 0.01}, 2: {"c | d": 0.05, "e | f": 0.0}}


class T(unittest.TestCase):
    def test_merge_and_cache(self):
        from sfagen import preflight
        calls = []

        def stub(robot, episodes, config):
            (e, _), = episodes; calls.append(e)
            return {k: {"min_m": v} for k, v in DIST[e].items()}
        with tempfile.TemporaryDirectory() as t:
            urdf = Path(t) / "r.urdf"; urdf.write_text("<robot/>"); cache = Path(t) / "cache"; cache.mkdir()
            arr = {e: (np.full((3, 2), e, np.float32), np.zeros((3, 2), np.float32)) for e in DIST}
            ctx = SimpleNamespace(robot=SimpleNamespace(cfg={"urdf": str(urdf)}), cache_dir=cache, base=Path(t),
                                  episodes=lambda: list(DIST), src=SimpleNamespace(arrays=lambda e: arr[e]))
            with mock.patch.object(preflight, "pairs_below_margin", stub):
                full = {}
                for e in DIST:
                    for k, v in DIST[e].items():
                        full[k] = min(full.get(k, 1e9), v)
                out = preflight.source_pair_minima(ctx, {"margin": 0.01})
                self.assertEqual(out, full); self.assertEqual(list(out), ["e | f", "a | b", "c | d"])
                self.assertEqual(sorted(calls), [0, 1, 2])
                self.assertEqual(preflight.source_pair_minima(ctx, {"margin": 0.01}), full); self.assertEqual(len(calls), 3)   # cached
                preflight.source_pair_minima(ctx, {"margin": 0.02}); self.assertEqual(len(calls), 6)                          # new key


if __name__ == "__main__":
    unittest.main()
