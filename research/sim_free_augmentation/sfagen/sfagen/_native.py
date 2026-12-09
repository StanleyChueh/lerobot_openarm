"""Optional compiled helpers (built on first use with the system C compiler into ~/.cache/sfagen; None if unavailable)."""
from __future__ import annotations
import ctypes, hashlib, os, subprocess
from pathlib import Path
import numpy as np

_lib = {}


def _build(name):
    flags = ["-O3", "-march=native", "-ffp-contract=off", "-fno-fast-math", "-fno-trapping-math"]   # S4n: vectorised, still no fused multiply-add / reassociation
    src = Path(__file__).with_name(f"_{name}.c"); h = hashlib.sha256(src.read_bytes() + " ".join(flags).encode()).hexdigest()[:12]
    out = Path(os.environ.get("SFAGEN_NATIVE_DIR", Path.home() / ".cache/sfagen")) / f"_{name}_{h}.so"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(["cc", *flags, "-shared", "-fPIC", str(src), "-o", str(tmp), "-lm"], check=True, capture_output=True)
        tmp.replace(out)
    return ctypes.CDLL(str(out))


def fitcore():
    """view_counts(m, x0, x1, y0, y1, W, ob, uk, dz|None, rc, R, prm[18] = Bm|o|lo|hi, margin, out[4]) on raw addresses, or None."""
    if "fit" not in _lib:
        try:
            L = _build("fitcore"); f = L.view_counts; P = ctypes.c_void_p; I = ctypes.c_int
            f.argtypes = [P, I, I, I, I, I, P, P, P, P, P, P, ctypes.c_double, P]
            f.restype = None
            call = f   # arguments: integer addresses (arr.ctypes.data, taken once by the caller) and ints / float
            _lib["fit"] = call
        except Exception:
            _lib["fit"] = None
    return _lib["fit"]


def fitloss():
    """(loss_views, world_rays, project_views) of _fitcore.c (speed S4n: object_fit.loss's per-view loop incl. hull + fill, exact), or None."""
    if "loss" not in _lib:
        try:
            L = _build("fitcore"); f = L.loss_views; P = ctypes.c_void_p; I = ctypes.c_int; D = ctypes.c_double
            f.argtypes = [I, P, P, P, P, P, P, P, P, P, P, P, P, P, I, P, D, D, D, P, P, P, ctypes.c_long, P]
            f.restype = None
            g = L.world_rays; g.argtypes = [P, P, ctypes.c_long, P]; g.restype = None
            h = L.project_views; h.argtypes = [I] + [P] * 11 + [D, I, P, P, P]; h.restype = I
            _lib["loss"] = (f, g, h)
        except Exception:
            _lib["loss"] = None
    return _lib["loss"]
