import sys, json, numpy as np
sys.path.insert(0, "."); from sfagen.context import Context; from sfagen.recon import Recon
S = "/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/rep1019/setup"
for t, cf, e in [("click_alarmclock", "cfg_R", 8), ("click_alarmclock", "cfg_R", 4)]:
    rec = Recon(Context(f"{S}/setup_{t}/{cf}.yaml"), e, "cuda:0"); o = rec.objects[0]; g = o["grasp_frame"]
    uv, z = rec.cam.project(rec.tcp(o["arm"], g)[:3, 3][None]); fs = rec._finger_sil(o["arm"], g)
    print(t, e, "W,H", rec.W, rec.H, "tcp uv", uv[0].round(1), "finger px in image", int(fs.sum()))
    print("  r26", json.dumps(rec.info.get("r26", {}))[:500]); print("  r33", json.dumps({k: v for k, v in rec.info.items() if k.startswith("r3")})[:400])
    del rec
