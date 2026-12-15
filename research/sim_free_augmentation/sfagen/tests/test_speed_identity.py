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


if __name__ == "__main__" and not os.environ.get("J_ONLY"):
    test_nanmedian_pool_synthetic(); test_nanmedian_pool_real_banks(); print("OK")


CFGS = ["/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/p04_a2/run/press_stapler/cfg_R.yaml",
        "/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/p04_a2/run/open_laptop/cfg_L.yaml"]


def test_clearance_margin_fast_path(n=400):
    """speed J: sign-only nearest() with the collision fast path gives the same sign as the exact search, and the same
    minimum and pair whenever the minimum is negative (the only values callers use), on real robot geometry."""
    from sfagen.context import Context
    from sfagen.clearance import Clearance
    rng = np.random.default_rng(1); seen = {"neg": 0, "pos": 0, "fast": 0}
    for cf in [c for c in CFGS if os.path.exists(c)]:
        r = Context(cf).robot; g = Clearance(r); lo, hi = r.m.lowerPositionLimit, r.m.upperPositionLimit
        lo, hi = np.where(np.isfinite(lo), lo, -np.pi), np.where(np.isfinite(hi), hi, np.pi)
        idx = np.arange(len(g.pairs))
        for k in range(n):
            q = pin_neutral = lo + (hi - lo) * rng.random(len(lo)) if k % 2 else (lo + hi) / 2 + (hi - lo) * .15 * rng.standard_normal(len(lo))
            q = np.clip(q, lo, hi); b = g.place(q); target = rng.uniform(0, .05, len(g.pairs)) * (k % 3 != 0)
            g.margin_eps = None; ref = g.nearest(b, idx, target, sign_only=True)
            g.margin_eps = 1e-4; new = g.nearest(b, idx, target, sign_only=True)
            assert (ref[0] >= 0) == (new[0] >= 0), (cf, k, ref, new)
            if ref[0] < 0:
                assert ref == new, (cf, k, ref, new); seen["neg"] += 1
            else:
                seen["pos"] += 1; seen["fast"] += new[1] == -1 and np.isinf(new[0])
    print("clearance fast path: same sign everywhere; identical minimum + pair on", seen["neg"], "negative cases;",
          seen["pos"], "non-negative (", seen["fast"], "answered by the collision test )")
    assert seen["neg"] > 20 and seen["pos"] > 20, seen   # speed is measured on real candidates (random poses sit near margins)


if __name__ == "__main__" and os.environ.get("J_ONLY"):
    test_clearance_margin_fast_path(); print("OK")
