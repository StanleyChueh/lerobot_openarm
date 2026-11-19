"""Build the R09 pipeline explainer page (single self-contained HTML) from r09_explainer_data.py and
camera_distribution.py outputs, the run's candidate records and (optionally) r09_reach_study.py's reach.json.
Usage: r09_explainer_page.py RUN_DIR CONFIG EXPLAINER_JSON CAMERA_JSON OUT.html [REACH_JSON [FEASIBILITY_JSON]]"""
import base64, collections, json, sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / "sfagen"))
from r09_reach_study import classify  # noqa: E402
from sfagen.context import Context  # noqa: E402

run, cfg, exj, camj, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5])
reach = json.loads(Path(sys.argv[6]).read_text()) if len(sys.argv) > 6 else None
feas = json.loads(Path(sys.argv[7]).read_text()) if len(sys.argv) > 7 else None
EX = json.loads(exj.read_text()); CAM = json.loads(camj.read_text())
groups = sorted(p for p in run.iterdir() if p.is_dir() and (p / "candidates").exists() and not p.name.endswith("_export"))
ctx = Context(cfg, groups[0])
src = {int(e): v["xyz"][:2] for e, v in CAM["sources"].items()}
targets = collections.defaultdict(lambda: dict(ok=0, n=0, why=collections.Counter(), by=collections.Counter()))
for g in groups:
    for cj in (g / "candidates").glob("ep*/checks.json"):
        e = int(cj.parent.name[2:])
        ot = json.loads((cj.parent / "generation_manifest.json").read_text())["config"]["variations"].get("object_targets") or {}
        for k, v in json.loads(cj.read_text()).items():
            if "_target_" not in k:
                continue
            xy = (np.asarray(src[e]) + np.asarray(v["shift_m"][:2])) if "shift_m" in v else np.asarray(ot["positions_xy_m"][int(k.split("_target_")[1][:3])])
            t = targets[tuple(np.round(xy, 3))]; t["n"] += 1; t["ok"] += v["pass"]; t["by"][e] += 1
            if not v["pass"]:
                t["why"][classify(v)] += 1
tlist = [dict(xy=list(k), ok=v["ok"], n=v["n"], why=v["why"].most_common(), sources=sorted(v["by"])) for k, v in targets.items()]
frame = ctx.src.load(CAM["plate_episode"], cams=[ctx.src.body]).frames[ctx.src.body][0]
img = "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])[1]).decode()
cam = dict(img=img, size=CAM["image_size"], plate=CAM["plate_episode"], sources=CAM["sources"], dots=CAM["dots"],
           blocked_uv=CAM["blocked_uv"])
proj = lambda P: ctx.cam.project(np.asarray(P, float))[0].round(1).tolist()  # noqa: E731
z0 = float(np.median([v["xyz"][2] for v in CAM["sources"].values()]))
for t in tlist:
    t["uv"] = proj([[*t["xy"], z0]])[0]
sel = json.loads((run / "selection.json").read_text())
ot0 = ctx.cfg["variations"]["object_targets"]
meta = dict(max_shift_cm=100 * ot0["max_shift_m"], min_shift_cm=100 * ot0["min_shift_m"], nearest=ot0["nearest_sources"],
            proposals=sum(t["n"] for t in tlist), passed=sum(t["ok"] for t in tlist), targets=len(tlist),
            usable=sum(t["ok"] > 0 for t in tlist), selected=len(sel["selection"]), table_z=z0,
            free_mm=1000 * ctx.cfg["checks"]["swept_clearance"]["free_m"], two_edge_mm=1000 * ctx.cfg["checks"]["swept_clearance"]["two_edge_m"])
D = dict(ex=EX, cam=cam, targets=tlist, meta=meta, reach=reach,
         feas=dict(summary=feas["summary"], targets=feas["targets"]) if feas else None)
page = (HERE / "r09_explainer_template.html").read_text().replace("__DATA__", json.dumps(D, separators=(",", ":")))
out.parent.mkdir(parents=True, exist_ok=True); out.write_text(page)
print(out, len(page) // 1024, "KB", meta)
