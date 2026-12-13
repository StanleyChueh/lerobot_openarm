# Dev probe: basket box (table pose) + fingers drawn at frame 0, the R47 static frame and the grasp frame; mask centroid drift.
import sys, json, numpy as np, cv2
sys.path.insert(0, "."); sys.path.insert(0, "tools")
from sfagen.context import Context; from sfagen.recon import Recon
from setup_score import box_corners, finger_vertices, draw
S = "/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/rep1019/setup"; O = sys.argv[1]
rows = []
for t, cf, e in [("place_can_basket", "cfg_LR", 9), ("place_object_basket", "cfg_LR", 7), ("place_can_basket", "cfg_LR", 3), ("place_object_basket", "cfg_LR", 5)]:
    rec = Recon(Context(f"{S}/setup_{t}/{cf}.yaml"), e, "cuda:0"); k = 1; o = rec.objects[k]; T = np.asarray(o["table"]); d = o["dims"]
    sf = rec.info.get("object_fit", {}).get(o["name"], {}).get("r47_static_frame"); g = o["grasp_frame"]; m = rec.masks[f"obj{k}"]
    cen = lambda j: np.argwhere(m[j] > 0).mean(0)[::-1].round(1).tolist()
    tiles = []
    for j in [0, sf or 0, min(g, len(rec.F) - 1)]:
        img = cv2.cvtColor(rec.F[j].copy(), cv2.COLOR_RGB2BGR); P = rec.obj_pose(k, j + rec.lag)
        uv, _ = rec.cam.project(box_corners(P, d)); draw(img, uv, (0, 0, 255))
        uv0, _ = rec.cam.project(box_corners(T, d)); draw(img, uv0, (0, 255, 0))
        fv = finger_vertices(rec, o["arm"], g); uf, _ = rec.cam.project(fv)
        for u in uf[::max(1, len(uf)//40)]: cv2.circle(img, tuple(int(v) for v in u), 2, (255, 0, 255), -1)
        cv2.putText(img, f"{t[:10]} ep{e} f{j}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2); tiles.append(cv2.resize(img, (400, 300)))
    rows.append(np.hstack(tiles))
    print(t, cf, e, "static", sf, "grasp", g, "centroid f0", cen(0), "static", cen(sf or 0), "grasp", cen(min(g, len(m)-1)), flush=True)
    del rec
cv2.imwrite(O, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
