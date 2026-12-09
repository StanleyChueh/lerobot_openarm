"""S2b: per-GPU slot lock for memory-heavy stages (SAM2 video). Off unless SFAGEN_<NAME>_SLOTS is set; the GPU is the one this
process sees (CUDA_VISIBLE_DEVICES). Lock files in SFAGEN_LOCK_DIR (default /tmp/sfagen_locks). Only scheduling: no numeric change."""
from __future__ import annotations
import contextlib, fcntl, os, time
from pathlib import Path


@contextlib.contextmanager
def gpu_slot(name):
    n = int(os.environ.get(f"SFAGEN_{name.upper()}_SLOTS", "0") or 0)
    if n <= 0:
        yield; return
    d = Path(os.environ.get("SFAGEN_LOCK_DIR", "/tmp/sfagen_locks")); d.mkdir(parents=True, exist_ok=True)
    gpu = (os.environ.get("CUDA_VISIBLE_DEVICES", "all") or "all").replace(",", "_")
    busy = None
    if os.environ.get(f"SFAGEN_{name.upper()}_PRIORITY") == "1":   # S2i: shared lock from queue entry to exit (see wait_idle)
        busy = open(d / f"{name}_busy_gpu{gpu}.lock", "w"); fcntl.flock(busy, fcntl.LOCK_SH)
    try:
        with _slot(d, name, gpu, n):
            yield
    finally:
        if busy is not None:
            fcntl.flock(busy, fcntl.LOCK_UN); busy.close()


@contextlib.contextmanager
def _slot(d, name, gpu, n):
    f = None
    while f is None:
        for k in range(n):
            h = open(d / f"{name}_gpu{gpu}_{k}.lock", "w")
            try:
                fcntl.flock(h, fcntl.LOCK_EX | fcntl.LOCK_NB); f = h; break
            except BlockingIOError:
                h.close()
        if f is None:
            time.sleep(0.5)
    try:
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN); f.close()


def leave_order_nice(name, key, scale=None):
    """S2g: critical path first. A demo leaving the `name` stage (e.g. the SAM2 queue) lowers its own CPU priority by how many
    demos of the same task (`key`) are still behind it: inc = round(scale * (N - 1 - k)), k = 0 for the first one out,
    N = SFAGEN_CRITICAL_NICE (demos per task). The last demo out (the critical path) keeps nice 0. Off when unset or 0.
    Only scheduling: no numeric change."""
    n = int(os.environ.get("SFAGEN_CRITICAL_NICE", "0") or 0); scale = float(os.environ.get("SFAGEN_CRITICAL_NICE_SCALE", 0.5)) if scale is None else scale
    if n <= 0:
        return None
    d = Path(os.environ.get("SFAGEN_LOCK_DIR", "/tmp/sfagen_locks")); d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{name}_order_{key}.cnt", "a+") as h:
        fcntl.flock(h, fcntl.LOCK_EX); h.seek(0); k = int(h.read().strip() or 0); h.seek(0); h.truncate(); h.write(str(k + 1)); h.flush()
        fcntl.flock(h, fcntl.LOCK_UN)
    inc = max(0, min(19, round(scale * (n - 1 - k))))
    if inc:
        os.nice(inc)
    return k


def wait_idle(name):
    """S2i: block until no process on this GPU is queued for or inside the `name` stage (SFAGEN_<NAME>_PRIORITY=1), so a
    lower-priority GPU stage does not slow the queue down. flock: a crashed holder releases automatically. Scheduling only."""
    if os.environ.get(f"SFAGEN_{name.upper()}_PRIORITY") != "1" or int(os.environ.get(f"SFAGEN_{name.upper()}_SLOTS", "0") or 0) <= 0:
        return 0.0
    d = Path(os.environ.get("SFAGEN_LOCK_DIR", "/tmp/sfagen_locks")); d.mkdir(parents=True, exist_ok=True)
    gpu = (os.environ.get("CUDA_VISIBLE_DEVICES", "all") or "all").replace(",", "_"); t = time.time()
    with open(d / f"{name}_busy_gpu{gpu}.lock", "w") as h:
        fcntl.flock(h, fcntl.LOCK_EX); fcntl.flock(h, fcntl.LOCK_UN)
    return time.time() - t
