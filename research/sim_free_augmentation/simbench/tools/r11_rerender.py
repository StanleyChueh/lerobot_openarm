"""R11: re-render, with the current render code, the selected episodes of an export dir whose render fingerprint is stale
(renders hard-linked from an older run, e.g. s1e on 2026-11-16, before render.py changed on 2026-11-18). A sample
re-render was NOT byte-identical (max 1-47 levels), so the old renders are not reused. The hard links are removed
before writing, so the older run's files stay untouched.
Usage: r11_rerender.py CFG EXPORT_DIR   (run from sfagen/)"""
import collections, sys
from pathlib import Path

sys.path.insert(0, ".")
from sfagen.context import Context  # noqa: E402
from sfagen.recon import Recon  # noqa: E402
from sfagen.render_stage import render_fingerprint, run_episode  # noqa: E402

cfg, W = sys.argv[1], Path(sys.argv[2]).resolve()
ctx = Context(cfg); ctx.work = W; body = W / "body"; todo = collections.defaultdict(set)
for fp in sorted(body.glob("*.fingerprint")):
    e, key = fp.stem.split("_", 1); todo[int(e)].add(key)
n = 0
for e, keys in sorted(todo.items()):
    rec = Recon(ctx, e, "cuda:0")
    stale = {k for k in keys if (body / f"{e}_{k}.fingerprint").read_text() != render_fingerprint(ctx, rec, k)}
    for k in stale:
        for ext in (".npy", ".json", ".fingerprint"):
            (body / f"{e}_{k}{ext}").unlink()  # drop the hard link only
    if stale:
        run_episode(ctx, rec, "cuda:0", keys=stale); n += len(stale)
    for k in keys:
        assert (body / f"{e}_{k}.fingerprint").read_text() == render_fingerprint(ctx, rec, k), (e, k)
    print(f"ep{e}: {len(stale)} re-rendered, {len(keys)} selected", flush=True)
print(f"{W.name}: {n} re-rendered, all fingerprints current")
