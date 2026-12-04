"""Optional compiled helpers (built on first use with the system C compiler into ~/.cache/sfagen; None if unavailable)."""
from __future__ import annotations
import ctypes, hashlib, os, subprocess
from pathlib import Path
import numpy as np

_lib = {}


def _build(name):
    src = Path(__file__).with_name(f"_{name}.c"); h = hashlib.sha256(src.read_bytes()).hexdigest()[:12]
    out = Path(os.environ.get("SFAGEN_NATIVE_DIR", Path.home() / ".cache/sfagen")) / f"_{name}_{h}.so"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True); tmp = out.with_suffix(f".{os.getpid()}.tmp")
        subprocess.run(["cc", "-O2", "-ffp-contract=off", "-fno-fast-math", "-shared", "-fPIC", str(src), "-o", str(tmp), "-lm"], check=True, capture_output=True)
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
