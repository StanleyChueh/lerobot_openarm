"""Speed changes must not change any output value (plan: agent-shared plans/2026-12-15-speed-plan.md)."""
import glob, os, time, warnings
import numpy as np
from sfagen.render import _nanmedian_pool

BANKS = "/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/p04_a2/run/*/*/cache/robot_atlas"


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=True) and \
        np.array_equal(np.signbit(a), np.signbit(b))


def test_nanmedian_pool_synthetic():
    rng = np.random.default_rng(0)
    for d in (2, 3, 4, 9, 10):
        P = rng.random((d, 500, 3), dtype=np.float32); P[rng.random(P.shape) < .5] = np.nan; P[:, :50] = np.nan
        P[:, 60, 1] = np.float32(-0.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = np.nanmedian(P, 0)
        assert _same(_nanmedian_pool(P), ref)


def test_nanmedian_pool_real_banks():
    groups = sorted(glob.glob(BANKS))
    if not groups:
        return print("skip: no saved banks")
    t_old = t_new = 0
    for g in groups:
        files = sorted(glob.glob(os.path.join(g, "*.npy")))
        if len(files) < 2:
            continue
        arrs = [np.load(f) for f in files]; n = min(len(a) for a in arrs)
        P = np.stack([a[:n] for a in arrs]).astype(np.float32)
        t = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = np.nanmedian(P, 0)
        t_old += time.time() - t; t = time.time(); new = _nanmedian_pool(P); t_new += time.time() - t
        assert _same(new, ref), g
    print(f"{len(groups)} banks identical; old {t_old:.1f} s, new {t_new:.1f} s")


if __name__ == "__main__":
    test_nanmedian_pool_synthetic(); test_nanmedian_pool_real_banks(); print("OK")
