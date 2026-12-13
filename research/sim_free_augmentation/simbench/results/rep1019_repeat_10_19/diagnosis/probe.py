# Dev probe: object mask pixel counts and fit/push info for the 4 setup-flagged demos (reads rep1019 setup outputs; writes nothing else).
import sys, json, numpy as np
sys.path.insert(0, "."); from sfagen.context import Context; from sfagen.recon import Recon
S = "/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/rep1019/setup"
for t, cf, e in [("click_alarmclock", "cfg_R", 8), ("click_alarmclock", "cfg_R", 4), ("grab_roller", "cfg_LR", 4), ("grab_roller", "cfg_LR", 3),
                 ("place_can_basket", "cfg_LR", 9), ("place_object_basket", "cfg_LR", 7), ("place_object_basket", "cfg_LR", 8)]:
    rec = Recon(Context(f"{S}/setup_{t}/{cf}.yaml"), e, "cuda:0")
    print(f"== {t} {cf} ep{e} T={rec.T} lag={rec.lag} objects={[(o['name'], o['arm'], o['grasp_frame'], [round(100*x,1) for x in o['dims']]) for o in rec.objects]}")
    for k, o in enumerate(rec.objects):
        m = rec.masks[f"obj{k}"]; px = np.array([int((m[j] > 0).sum()) for j in range(len(m))])
        print(f"  obj{k} mask px: frame0 {px[0]}, frames>=30px {int((px>=30).sum())}/{len(px)}, max {px.max()}, median {int(np.median(px))}")
        print("  objects info:", json.dumps({a: b for a, b in rec.info.get("objects", {}).get(o["name"], {}).items() if not isinstance(b, list) or len(b) < 8})[:600])
        print("  object_fit info:", json.dumps(rec.info.get("object_fit", {}).get(o["name"], {}))[:700])
    del rec
