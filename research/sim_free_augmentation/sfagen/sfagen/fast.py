"""Speed driver: the whole generation (reconstruct -> plan+check -> render -> build -> verify) with several worker processes
per GPU, same outputs as the stage-by-stage pipeline.
  reconstruct  one job per source episode (recon cache), sharded over the workers
  plan+check   speculative lazy selection: sfagen.lazy.select is run with every unknown candidate assumed to pass, which
               lists the candidates it would ask for; that batch is planned + checked in parallel by the workers that own
               the source episodes; repeat until the selector asks for nothing unknown. --schedule continuous (default, speed
               A+E): no rounds; the selector reruns on every result (candidates being checked count as passing) and each
               idle worker takes the first asked candidate of a source it holds, else borrows the first asked one (any worker
               loads a source on demand: ~2 s, ~0.2 GB RAM; at most one borrowed source per worker, for GPU memory). The owner still writes checks.json, with the other workers'
               records, in variation order. --schedule rounds: the previous batch rounds. The selector only ever consumes real
               results, so the kept set equals the eager / lazy one; evaluated candidates write the same npz and checks records.
  render       selected episodes, grouped per source episode (one Renderer per source), sharded over the workers
  build        one LeRobot export per episode group (streaming encoding), then verify
Usage: python -m sfagen.fast RUN_DIR SELECT_CFG N CFG [CFG ...] [--workers 8] [--plan-workers W] [--schedule continuous|rounds] [--gpus 0,1] [--stages recon,plan,render,build]
  --plan-workers: workers for plan+check only (default --workers); the extra ones exit before render, whose memory sets --workers.
Writes RUN_DIR/fast_timing.json (wall seconds per stage) and RUN_DIR/lazy_selection.json."""
from __future__ import annotations
import collections, json, multiprocessing as mp, os, sys, time, traceback
from pathlib import Path


def _job_mem():
    """M4: (RAM this job cannot give back, its limit): cgroup v2 anon + shmem against memory.max (systemd-run MemoryMax), else the system's."""
    try:
        cg = "/sys/fs/cgroup" + open("/proc/self/cgroup").read().strip().split("::", 1)[1]
        st = dict(l.split() for l in open(cg + "/memory.stat")); mx = open(cg + "/memory.max").read().strip()
        if mx != "max":
            return int(st["anon"]) + int(st["shmem"]), int(mx)
    except (OSError, IndexError, KeyError, ValueError):
        pass
    m = {l.split(":")[0]: int(l.split()[1]) * 1024 for l in open("/proc/meminfo")}
    return m["MemTotal"] - m["MemAvailable"], m["MemTotal"]


def _is_oom(err):                          # S2c: cuBLAS / CUDA allocation failures are memory peaks too
    import torch
    return isinstance(err, torch.OutOfMemoryError) or (isinstance(err, RuntimeError) and any(x in str(err) for x in ("CUBLAS_STATUS", "out of memory")))


def _oom_retry(fn, wid, what, tries=4, on_oom=None):
    """Run fn; a CUDA OOM (memory peaks of other workers on the same GPU) reruns it after a pause: same inputs -> same result.
    on_oom(): frees this worker's recomputable GPU caches first (M3; the caches are rebuilt with identical values)."""
    import gc, torch
    for k in range(tries):
        try:
            return fn()
        except Exception as err:
            if k == tries - 1 or not _is_oom(err):
                raise
            where = [f"{fr.filename.rsplit('/', 1)[-1]}:{fr.lineno} {fr.name}" for fr in traceback.extract_tb(err.__traceback__) if "/sfagen/" in fr.filename][-4:]
            print(f"worker {wid}: CUDA OOM on {what}, retry {k + 1}; at {' < '.join(reversed(where))}; allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB,"
                  f" reserved {torch.cuda.memory_reserved() / 2**30:.2f} GiB; {str(err).splitlines()[0][:200]}", file=sys.stderr, flush=True)
        if on_oom is not None:
            on_oom()
        gc.collect(); torch.cuda.empty_cache(); time.sleep(20 * (k + 1))


def _worker(wid, gpu, inbox, outbox):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if os.environ.get("SFAGEN_CUDA_BLOCKING_SYNC") == "1":   # S2d: a worker waiting on its GPU sleeps instead of spinning a CPU core
        import ctypes                                          # (scheduling only; set before torch creates the primary context)
        cu = ctypes.CDLL("libcuda.so.1"); d = ctypes.c_int()
        if cu.cuInit(0) == 0 and cu.cuDeviceGet(ctypes.byref(d), 0) == 0:
            cu.cuDevicePrimaryCtxSetFlags_v2(d, 4)             # CU_CTX_SCHED_BLOCKING_SYNC
    import numpy as np
    from .context import Context
    ctxs, gens, checkers, owned = {}, {}, {}, set()

    def drop_caches():          # M3: per-frame state caches of the quality-gate renderers (2.5-4 GB per 250-frame demo) are pure caches
        n = 0
        for g in gens.values():
            R = getattr(g, "_qR", None)
            if R is not None:
                n += len(R._cache) + len(R.__dict__.get("_lcache", {})); R._cache.clear(); R.__dict__.get("_lcache", {}).clear()
        print(f"worker {wid}: dropped {n} cached renderer frame states before the OOM retry", file=sys.stderr, flush=True)

    def ctx_of(cf):
        if cf not in ctxs:
            ctxs[cf] = Context(cf)
        return ctxs[cf]
    while True:
        msg = inbox.get()
        if msg is None:
            break
        kind, payload = msg
        try:
            if kind == "recon":
                from .recon import Recon
                cf, e = payload; t0 = time.time()
                _oom_retry(lambda: Recon(ctx_of(cf), e, "cuda:0", keep_masks=False), wid, f"{cf} ep{e}")   # S4r: cache only
                outbox.put(("recon", wid, (cf, e, time.time() - t0)))
            elif kind == "own":            # load the generators of the source episodes this worker owns
                ctxs.clear(); checkers.clear(); owned.update(payload)   # configs were rewritten after reconstruction (frozen source positions)
                from .checks import Checker
                from .recon import Recon
                from .generate import EpisodeGenerator
                for cf, e in payload:
                    ctx = ctx_of(cf)
                    if cf not in checkers:
                        checkers[cf] = Checker(ctx); checkers[cf].envelope(ctx.episodes())
                    rec = Recon(ctx, e, "cuda:0"); gens[(cf, e)] = EpisodeGenerator(ctx, rec, checkers[cf], log=lambda *a: None)
                    rb = ctx.cfg.get("render", {}).get("rig_background")
                    if rb:                 # R59: this demo's free-table median while its reconstruction is loaded anyway
                        from .rig_background import demo_free_median
                        part = Path(rb).parent / "rigbg_parts" / f"{Path(cf).stem}_ep{e}.npy"; part.parent.mkdir(exist_ok=True)
                        np.save(part, demo_free_median(rec, geo=bool(ctx.cfg["render"].get("rig_geo"))).astype(np.float16))
                    if ctx.cfg.get("render", {}).get("robot_atlas_pool") is True:   # R63: this demo's robot colour bank, for the other demos
                        from .render_stage import save_robot_bank
                        save_robot_bank(ctx, rec)
                outbox.put(("own", wid, {f"{cf}|{e}": [(k, fam, obj, np.asarray(d, float).tolist()) for k, fam, obj, d in gens[(cf, e)].variations()] for cf, e in payload}))
            elif kind == "eval":
                out = []
                for cf, e, key, fam, obj, d in payload:
                    if (cf, e) not in gens:   # speed A+E: a source this worker does not own (its own-step outputs already exist)
                        import gc, torch      # keep at most one borrowed source: each holds a quality-gate renderer on the GPU
                        for k in [k for k in gens if k not in owned]:
                            del gens[k]
                        gc.collect(); torch.cuda.empty_cache()
                        from .checks import Checker
                        from .recon import Recon
                        from .generate import EpisodeGenerator
                        ctx = ctx_of(cf)
                        if cf not in checkers:
                            checkers[cf] = Checker(ctx); checkers[cf].envelope(ctx.episodes())
                        gens[(cf, e)] = EpisodeGenerator(ctx, Recon(ctx, e, "cuda:0"), checkers[cf], log=lambda *a: None)
                    ck = _oom_retry(lambda: gens[(cf, e)].evaluate(key, fam, obj, np.asarray(d, float)), wid, f"{cf} ep{e} {key}", on_oom=drop_caches)
                    out.append(((cf, e, key), bool(ck["pass"]), "swept_clearance" in ck, ck))
                    import torch
                    free, total = torch.cuda.mem_get_info()
                    if free < 0.2 * total:     # GPU nearly full: hand this worker's cached blocks back so the other workers on the GPU can allocate (no numeric change)
                        torch.cuda.empty_cache()
                outbox.put(("eval", wid, out))
            elif kind == "vars":           # P0-4 Amendment 2 top-up: this worker's candidates under an object_targets override
                from .generate import variation_list
                res = {}
                for cf, e, over in payload:
                    c = {**ctx_of(cf).cfg}; v = dict(c["variations"]); v["object_targets"] = {**v["object_targets"], **over}; c["variations"] = v
                    res[f"{cf}|{e}"] = [(k, fam, obj, np.asarray(d, float).tolist()) for k, fam, obj, d in variation_list(c, gens[(cf, e)].rec)]
                outbox.put(("vars", wid, res))
            elif kind == "finish":
                for cf, e, extra, order in payload:
                    gens[(cf, e)].finish(extra, order)
                import gc, torch      # R67: planning state stays on the GPU otherwise and render at W=6 runs out of memory
                gens.clear(); checkers.clear(); gc.collect(); torch.cuda.empty_cache()
                outbox.put(("finish", wid, len(payload)))
            elif kind == "render":
                from .recon import Recon
                from . import render_stage
                cf, e, keys = payload; t0 = time.time(); ctx = ctx_of(cf); rec = Recon(ctx, e, "cuda:0")
                n = render_stage.run_episode(ctx, rec, "cuda:0", log=lambda *a: None, keys=keys); outbox.put(("render", wid, (cf, e, n, time.time() - t0)))
        except Exception:
            outbox.put(("error", wid, (wid, kind, traceback.format_exc())))


class Pool:
    def __init__(self, n, gpus):
        cx = mp.get_context("spawn"); self.out = cx.Queue(); self.ins = []; self.procs = []
        for i in range(n):
            q = cx.Queue(); p = cx.Process(target=_worker, args=(i, gpus[i % len(gpus)], q, self.out), daemon=True); p.start()
            self.ins.append(q); self.procs.append(p)

    def _abort(self, msg):                 # fail fast: busy workers + queue feeder threads otherwise block interpreter exit for hours
        for p in self.procs:
            p.terminate()
        for q in (*self.ins, self.out):
            q.cancel_join_thread()
        raise RuntimeError(msg)

    def get(self, poll=30):
        import queue
        while True:
            try:
                kind, wid, payload = self.out.get(timeout=poll)
                break
            except queue.Empty:            # a worker killed from outside (e.g. OOM, 12-09 dustbin) never reports: do not wait forever
                dead = [(i, p.exitcode) for i, p in enumerate(self.procs) if p.exitcode is not None]
                if dead:
                    self._abort(f"worker(s) died without reporting (index, exit code): {dead}")
        if kind == "error":
            self._abort(f"worker {payload[0]} failed in {payload[1]}:\n{payload[2]}")
        return kind, wid, payload

    def map(self, jobs, limit=None, on_result=None):   # jobs: list of (worker index or None, kind, payload); returns results in finish order
        free = list(range(limit or len(self.ins))); pending = list(jobs); res = []; busy = {}   # limit: only workers 0..limit-1
        assert all(j[0] is None or j[0] in free for j in jobs), "job pinned to a worker outside the limit"
        while pending or busy:
            while pending and free:
                job = next((j for j in pending if j[0] is None or j[0] in free), None)
                if job is None:
                    break
                pending.remove(job); w = job[0] if job[0] is not None else free[0]; free.remove(w); self.ins[w].put((job[1], job[2])); busy[w] = job
            kind, w, payload = self.get(); res.append((kind, payload)); busy.pop(w); free.append(w)
            if on_result is not None:
                on_result(kind, payload)
        return res

    def send(self, w, kind, payload):     # speed A+E: one job to one worker; the caller collects results with get()
        self.ins[w].put((kind, payload))

    def shrink(self, n):                   # speed W: the plan-only workers exit before render (they hold no state after "finish")
        for q in self.ins[n:]:
            q.put(None)
        for p in self.procs[n:]:
            p.join(timeout=60)
        self.ins, self.procs = self.ins[:n], self.procs[:n]

    def close(self):
        for q in self.ins:
            q.put(None)
        for p in self.procs:
            p.join(timeout=60)


def _combine_rigbg(cfgs, eps):
    """R59: combine the per-demo free-table medians of every group of the task (one rig camera) once all demos saved theirs."""
    import numpy as np, yaml
    for rb in sorted({yaml.safe_load(Path(cf).read_text()).get("render", {}).get("rig_background") for cf in cfgs} - {None}):
        if not Path(rb).exists():
            from .rig_background import combine
            parts = sorted((Path(rb).parent / "rigbg_parts").glob("*.npy")); n_demos = sum(len(eps[cf]) for cf in cfgs)
            assert len(parts) == n_demos, f"R59: {len(parts)} rig-background parts for {n_demos} demos; rerun the plan stage"
            B, cons = combine([np.load(p).astype(np.float32) for p in parts], fill=any(yaml.safe_load(Path(cf).read_text()).get("render", {}).get("rig_geo") for cf in cfgs)); np.save(rb, B.astype(np.float32))
            Path(rb).with_suffix(".json").write_text(json.dumps({"demos": {p.stem: c for p, c in zip(parts, cons)}, "defined_frac": float(np.isfinite(B[..., 0]).mean())}, indent=1))


def main():
    import numpy as np, yaml
    from .lazy import select
    a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d  # noqa: E731
    W = int(opt("--workers", 8)); WP = int(opt("--plan-workers", W)); SCHED = opt("--schedule", "continuous"); gpus = [int(g) for g in opt("--gpus", "0,1").split(",")]
    stages = opt("--stages", "recon,plan,render,build").split(",")
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))]
    run, sel_cfg, N, cfgs = Path(pos[0]).resolve(), pos[1], int(pos[2].split("=")[-1]), [str(Path(c).resolve()) for c in pos[3:]]
    scfg = yaml.safe_load(Path(sel_cfg).read_text()); step = .03
    src = {int(k): np.asarray(v, float) for k, v in scfg["variations"]["object_targets"]["source_positions_xy_m"].items()}
    cell = lambda p: tuple(int(v) for v in np.round(np.asarray(p, float) / step))  # noqa: E731
    grp = {cf: Path(yaml.safe_load(Path(cf).read_text())["work_dir"]).name for cf in cfgs}
    def episodes(cf):          # same as Context.episodes() without loading the robot
        c = yaml.safe_load(Path(cf).read_text()); e = c["source"].get("episodes", "all")
        if e != "all":
            return [int(x) for x in e]
        return list(range(json.loads((Path(c["source"]["root"]) / "meta/info.json").read_text())["total_episodes"]))
    eps = {cf: episodes(cf) for cf in cfgs}
    timing = {}; pool = Pool(max(W, WP), gpus); T0 = time.time()
    items = [(cf, int(e)) for cf in cfgs for e in eps[cf]]
    # longest jobs first is not knowable; keep source order
    if "recon" in stages:
        t0 = time.time(); r = pool.map([(None, "recon", it) for it in items], limit=W); timing["reconstruct"] = round(time.time() - t0, 1)
        timing["reconstruct_per_episode_s"] = {f"{grp[cf]}:{e}": round(s, 1) for _, (cf, e, s) in r}
        print("reconstruct", timing["reconstruct"], "s", flush=True)

    if "plan" in stages:
        # target assignment needs each source object position exactly as reconstructed: freeze them (as the serial pipeline does)
        pos = {}
        for cf in cfgs:
            c = yaml.safe_load(Path(cf).read_text()); obj = c["variations"]["object_targets"]["object"]; cache = Path(c["work_dir"]) / "cache"
            for e in eps[cf]:
                z = np.load(cache / f"recon_ep{e}.npz", allow_pickle=True)
                o = next(o for o in json.loads(str(z["objects"])) if o["name"] == obj); pos[int(e)] = [float(v) for v in np.asarray(o["table"])[:2, 3]]
        shift = {}
        for f in dict.fromkeys(cfgs + [str(Path(sel_cfg).resolve())]):
            c = yaml.safe_load(Path(f).read_text()); old = c["variations"]["object_targets"].get("source_positions_xy_m", {})
            shift.update({e: round(100 * float(np.hypot(*(np.array(p) - np.array(old[e])))), 4) for e, p in pos.items() if e in old})
            c["variations"]["object_targets"]["source_positions_xy_m"] = {**{int(k): v for k, v in old.items()}, **{e: p for e, p in pos.items() if f == str(Path(sel_cfg).resolve()) or e in eps.get(f, [])}}
            Path(f).write_text(yaml.safe_dump(c, sort_keys=False))
        src = {int(k): np.asarray(v, float) for k, v in yaml.safe_load(Path(sel_cfg).read_text())["variations"]["object_targets"]["source_positions_xy_m"].items()}
        timing["source_position_shift_cm_max"] = max(shift.values()) if shift else None
        t0 = time.time(); owner = {it: i % WP for i, it in enumerate(items)}; mem0 = _job_mem()[0]
        res = pool.map([(w, "own", [it for it in items if owner[it] == w]) for w in range(WP) if any(owner[it] == w for it in items)])
        var = {}
        for _, d in res:
            for k, v in d.items():
                cf, e = k.rsplit("|", 1); var[(cf, int(e))] = v
        if any(yaml.safe_load(Path(cf).read_text()).get("render", {}).get("quality_gate") for cf in cfgs):
            _combine_rigbg(cfgs, eps)   # R65c: the quality gate in plan+check needs the rig background now
        timing["plan_setup"] = round(time.time() - t0, 1)
        per_src = max(1.3 * (_job_mem()[0] - mem0) / len(items), 2**30); loading = set()   # M4: RAM one loaded source costs a worker (x1.3: quality-gate renderer comes later)
        timing["ram_per_source_gb"] = round(per_src / 2**30, 2)
        rows = []
        for cf in sorted(cfgs, key=lambda c: grp[c]):
            for e in sorted((it[1] for it in items if it[0] == cf), key=lambda e: f"ep{e}"):
                for key, fam, obj, d in var[(cf, e)]:
                    shift = np.zeros(3) if fam == "interaction_timing" else np.asarray(d, float)
                    p = src[e] + shift[:2] if fam in ("object_workspace", "object_position") else src[e]
                    rows.append({"group": grp[cf], "cfg": cf, "source": e, "key": key, "family": fam, "obj": obj, "d": d, "score": 0.0,
                                 "shift_cm": 100 * float(np.hypot(*shift[:2])), "pos": [float(x) for x in p], "cell": cell(p)})
        assert SCHED in ("continuous", "rounds"), SCHED
        known = {}; stats = collections.Counter(); rounds = 0; records = {}; inflight = {}; idle = list(range(WP))
        mine = {w: {it for it in items if owner[it] == w} for w in range(WP)}; has = {w: set(mine[w]) for w in range(WP)}
        topup = yaml.safe_load(Path(cfgs[0]).read_text())["variations"]["object_targets"].get("topup") or []
        tier = 0; topped = []
        while True:
            need = []

            def ev(r):
                k = (r["cfg"], r["source"], r["key"])
                if k in known:
                    return known[k]
                if k not in inflight:
                    need.append(r)
                return True                          # speculative: assume it passes, to see what the selector asks next
            keep = select([dict(r) for r in rows], src, N, step, ev)
            if not need and not inflight and len(keep) < N and tier < len(topup):
                # Amendment 2 top-up: the pool is exhausted before N -> enlarge it with the next fixed override (more source
                # demos per target, then a finer grid over the same area) and rerun the same selector on the larger pool,
                # reusing every known outcome. Tasks that reach N never get here, so their selection is unchanged.
                over = topup[tier]; tier += 1; have = {(r["cfg"], r["source"], r["key"]) for r in rows}
                seen = {(r["cfg"], r["source"], tuple(np.round(r["pos"], 6))) for r in rows}; added = 0
                for _, d in pool.map([(w, "vars", [(it[0], it[1], over) for it in items if owner[it] == w]) for w in range(WP) if any(owner[it] == w for it in items)]):
                    for kk, v in d.items():
                        cf, e = kk.rsplit("|", 1); e = int(e)
                        for key, fam, obj, dd in v:
                            sh = np.asarray(dd, float); p = src[e] + sh[:2] if fam in ("object_workspace", "object_position") else src[e]
                            if (cf, e, key) in have or (cf, e, tuple(np.round(p, 6))) in seen:
                                continue
                            have.add((cf, e, key)); seen.add((cf, e, tuple(np.round(p, 6)))); var[(cf, e)].append((key, fam, obj, dd)); added += 1
                            rows.append({"group": grp[cf], "cfg": cf, "source": e, "key": key, "family": fam, "obj": obj, "d": dd, "score": 0.0,
                                         "shift_cm": 100 * float(np.hypot(*sh[:2])), "pos": [float(x) for x in p], "cell": cell(p)})
                rows.sort(key=lambda r: (grp[r["cfg"]], f"ep{r['source']}"))   # stable: groups by name, episodes in 'ep*' order, keys in variation order
                topped.append({"tier": tier, "override": over, "added": added, "selected_before": len(keep)})
                print("top-up", tier, over, "added", added, "candidates; selected before", len(keep), flush=True)
                continue
            if not need and not inflight:
                break
            if SCHED == "continuous":
                taken = set()
                for w in list(idle):             # affinity: each idle worker takes the first asked candidate (selector order)
                    avail = [r for r in need if id(r) not in taken]   # of a source it holds, else borrows the first one
                    if not avail:
                        break
                    r = next((r for r in avail if (r["cfg"], r["source"]) in has[w]), None)
                    if r is None:   # M4: a first borrowed source adds a whole episode to this worker's RAM; wait for a holder unless it fits
                        used, cap = _job_mem()
                        if not (has[w] - mine[w]) and inflight and used + per_src * (len(loading) + 1) > 0.85 * cap:
                            stats["borrow_waits_ram"] += 1; continue
                        r = avail[0]
                    it = (r["cfg"], r["source"])
                    taken.add(id(r)); idle.remove(w); stats["asked"] += 1; inflight[(r["cfg"], r["source"], r["key"])] = w
                    if it not in has[w]:
                        if not (has[w] - mine[w]):
                            loading.add(w)
                        has[w] = mine[w] | {it}; stats["borrowed_loads"] += 1
                    pool.send(w, "eval", [(r["cfg"], r["source"], r["key"], r["family"], r["obj"], r["d"])])
                _, w, out = pool.get(); idle.append(w); idle.sort(); loading.discard(w)
                for k, ok, cert, rec in out:
                    del inflight[k]; known[k] = ok; stats["evaluated"] += 1; stats["passed"] += ok; stats["certificate_runs"] += cert
                    if w != owner[(k[0], k[1])]:
                        records[k] = rec; stats["evaluated_off_owner"] += 1
                continue
            rounds += 1; batches = collections.defaultdict(list)
            for r in need:
                batches[owner[(r["cfg"], r["source"])]].append((r["cfg"], r["source"], r["key"], r["family"], r["obj"], r["d"]))
            jobs = []
            for w, b in batches.items():                       # split big batches so one worker is not the tail
                jobs += [(w, "eval", b[i:i + 4]) for i in range(0, len(b), 4)]
            for _, out in pool.map(jobs):
                for k, ok, cert, _ in out:
                    known[k] = ok; stats["evaluated"] += 1; stats["passed"] += ok; stats["certificate_runs"] += cert
            print("round", rounds, "asked", len(need), "evaluated so far", stats["evaluated"], flush=True)
        fin = collections.defaultdict(list)
        for it in items:
            v = var[it]; extra = {k: records.get((it[0], it[1], k)) or {"pass": False, "family": fam, "shift_m": np.asarray(d, float).tolist(), "lazy_unevaluated": True}
                                  for k, fam, obj, d in v}   # A+E: records checked by other workers, else never evaluated
            fin[owner[it]].append((it[0], it[1], extra, [k for k, *_ in v]))
        pool.map([(w, "finish", f) for w, f in fin.items()])
        timing["plan_check"] = round(time.time() - t0, 1)
        sel = {"rule": f"N={N} speculative lazy (sfagen.fast)", "schedule": SCHED, "planned_candidates": len(rows), **stats, "rounds": rounds, "selected": len(keep),
               **({"topup": topped} if topped else {}),
               "selection": [{k: v for k, v in r.items() if k not in ("cell", "obj", "d", "cfg")} for r in keep]}
        (run / "lazy_selection.json").write_text(json.dumps(sel, indent=1, default=float))
        print("plan+check", timing["plan_check"], "s", {k: v for k, v in sel.items() if k != "selection"}, flush=True)
    pool.shrink(W)
    here = Path(__file__).resolve().parents[1]; build_env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpus[0])}; early = None
    if "render" in stages:
        t0 = time.time(); sel = json.loads((run / "lazy_selection.json").read_text())["selection"]
        _combine_rigbg(cfgs, eps)
        timing["rig_background_combine"] = round(time.time() - t0, 1)
        cf_of = {grp[cf]: cf for cf in cfgs}; per = collections.defaultdict(list)
        for r in sel:
            per[(cf_of[r["group"]], r["source"])].append(r["key"])
        jobs = sorted(per.items(), key=lambda kv: -len(kv[1]))          # biggest source first
        if "build" in stages and os.environ.get("SFAGEN_EARLY_BUILD", "1") == "1":   # speed O: a source's part builds while the others render
            from .parallel_build import EarlyBuilds
            multi = {g for g in grp.values() if sum(1 for cf, e in per if grp[cf] == g) > 1}
            early = EarlyBuilds(run, here, build_env, multi, int(os.environ.get("SFAGEN_EARLY_BUILD_PROCS", 3)), _job_mem, log=lambda m: print(m, flush=True))
        r = pool.map([(None, "render", (cf, e, keys)) for (cf, e), keys in jobs],
                     on_result=(lambda kind, pl: early.submit(grp[pl[0]], pl[0], pl[1], per[(pl[0], pl[1])])) if early else None)
        timing["render"] = round(time.time() - t0, 1)
        print("render", timing["render"], "s", flush=True)
    pool.close()
    if "build" in stages:
        import subprocess
        t0 = time.time()
        sel = json.loads((run / "lazy_selection.json").read_text())["selection"]; groups = sorted({r["group"] for r in sel})
        tools = here.parent / "simbench/tools"
        env = build_env
        subprocess.run([sys.executable, "-B", str(tools / "balanced_select.py"), str(run), sel_cfg, f"N={N}"], check=True, env=env, cwd=str(tools.parent), capture_output=True)
        from .parallel_build import build_groups    # one part per (group, source episode), merged back into <group>_export/dataset
        bp = int(os.environ.get("SFAGEN_BUILD_PROCS", min(8, max(1, (os.cpu_count() or 3) // 3))))   # ~3 cores + ~3 GB RAM per build process
        build_groups([(g, next(c for c in cfgs if grp[c] == g), run / f"{g}_export", f"local/{run.name}_{g}") for g in groups], here, env, bp, early=early)
        timing["build"] = round(time.time() - t0, 1); t1 = time.time()
        procs = [subprocess.Popen([sys.executable, "-B", "-m", "sfagen", "verify", next(c for c in cfgs if grp[c] == g), "--work-dir", str(run / f"{g}_export")],
                                  cwd=str(here), env=env, stdout=open(run / f"verify_{g}.log", "w"), stderr=subprocess.STDOUT) for g in groups]
        for p in procs:
            assert p.wait() == 0, "verify failed"
        timing["verify"] = round(time.time() - t1, 1)
    timing["total"] = round(time.time() - T0, 1); timing["workers"] = W; timing["plan_workers"] = WP; timing["schedule"] = SCHED; timing["gpus"] = gpus
    (run / "fast_timing.json").write_text(json.dumps(timing, indent=1)); print(json.dumps({k: v for k, v in timing.items() if not k.endswith("per_episode_s")}), flush=True)


if __name__ == "__main__":
    main()
