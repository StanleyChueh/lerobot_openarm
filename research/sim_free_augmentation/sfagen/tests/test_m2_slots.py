"""M2 self-check through the real fast.Pool/_worker: fake generators whose evaluate raises torch.OutOfMemoryError
while another worker on the same GPU is inside evaluate. Pass = every eval returns, and each OOM'd candidate's
rerun happened with no other evaluate active on that GPU (the run-alone guarantee)."""
import multiprocessing as mp, sys, time
SFA = __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))

def target(wid, gpu, inbox, outbox, slots, active, log):
    sys.path.insert(0, SFA)
    import torch, sfagen.fast as F, sfagen.context, sfagen.checks, sfagen.recon, sfagen.generate
    class Ctx:
        def __init__(self, cf): self.cfg = {}
        def episodes(self): return []
    class Chk:
        def __init__(self, ctx): pass
        def envelope(self, eps): pass
    class Gen:
        def __init__(self, *a, **k): pass
        def evaluate(self, key, fam, obj, d):
            with active.get_lock(): active.value += 1; others = active.value - 1
            try:
                time.sleep(0.3)
                with active.get_lock(): others = max(others, active.value - 1)
                if others > 0:
                    log.put((wid, key, "oom", others)); raise torch.OutOfMemoryError("fake")
                log.put((wid, key, "ok", others)); return {"pass": True}
            finally:
                with active.get_lock(): active.value -= 1
    sfagen.context.Context = Ctx; sfagen.checks.Checker = Chk; sfagen.recon.Recon = lambda *a, **k: None; sfagen.generate.EpisodeGenerator = Gen
    F._worker(wid, gpu, inbox, outbox, slots)

if __name__ == "__main__":
    sys.path.insert(0, SFA); import sfagen.fast as F
    cx = mp.get_context("spawn"); active = cx.Value("i", 0); log = cx.Queue()
    orig = F._worker
    F._worker = None   # Pool must pass our target; build Pool-like state with the real slot construction
    class P(F.Pool):
        def __init__(self, n, gpus):
            import collections
            self.out = cx.Queue(); self.ins = []; self.procs = []
            per = collections.Counter(gpus[i % len(gpus)] for i in range(n))
            self.slots = slots = {g: (cx.Semaphore(k), cx.Lock(), k) for g, k in per.items()}
            for i in range(n):
                q = cx.Queue(); p = cx.Process(target=target, args=(i, gpus[i % len(gpus)], q, self.out, slots[gpus[i % len(gpus)]], active, log), daemon=True); p.start()
                self.ins.append(q); self.procs.append(p)
    pool = P(3, [0])
    for w in range(3):
        pool.send(w, "eval", [("cf", w, f"k{w}_{j}", "fam", 0, [0.0]) for j in range(2)])
    res = [pool.get() for _ in range(3)]; pool.shrink(0)
    rows = []
    while not log.empty(): rows.append(log.get())
    ooms = [r for r in rows if r[2] == "oom"]; oks = {r[1]: r for r in rows if r[2] == "ok"}
    print("results:", [(k, len(p)) for k, w, p in res]); print("ooms:", ooms)
    assert all(k == "eval" and len(p) == 2 for k, w, p in res), res
    assert ooms, "test produced no OOM: inconclusive"
    for _, key, _, _ in ooms:
        assert key in oks and oks[key][3] == 0, (key, oks.get(key))
    print("PASS: %d OOMs, each rerun alone on the GPU" % len(ooms))
