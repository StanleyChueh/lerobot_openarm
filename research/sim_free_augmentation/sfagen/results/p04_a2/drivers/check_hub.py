"""Pre-push checks per packaged task (hub/<task>/{source,synthetic,mixed}): episode counts (10/100/110); source = demo_clean 10..19
(subset.json); synthetic-only holds no real episode (provenance + no is_synthetic=0 rows); mixed is_synthetic count = synthetic frames;
identical camera keys + image shapes in all three (SmolVLA rename-map pitfall); state/action shapes equal. Writes hub/check.json."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent / "hub"; res = {}
for t in sys.argv[1:] or sorted(p.name for p in H.iterdir() if p.is_dir()):
    d = H / t; info = {k: json.loads((d / k / "meta/info.json").read_text()) for k in ("source", "synthetic", "mixed")}
    cams = {k: {f: tuple(v["shape"]) for f, v in i["features"].items() if f.startswith("observation.images.")} for k, i in info.items()}
    sa = {k: (tuple(i["features"]["observation.state"]["shape"]), tuple(i["features"]["action"]["shape"])) for k, i in info.items()}
    sub = json.loads((d / "source/subset.json").read_text())
    prov = json.loads((d / "synthetic/meta/sfa_provenance_merged.json").read_text())["episodes"]
    mix = pd.concat([pd.read_parquet(p, columns=["is_synthetic"]) for p in sorted((d / "mixed/data").rglob("*.parquet"))])
    flag = np.concatenate(mix["is_synthetic"].map(np.atleast_1d).to_numpy()).astype(float)
    c = {"source_eps": info["source"]["total_episodes"] == 10, "synthetic_eps": info["synthetic"]["total_episodes"] == 100,
         "mixed_eps": info["mixed"]["total_episodes"] == 110, "source_rule_10_19": sub["rule"].startswith("demo_clean episodes 10..19"),
         "synthetic_has_no_real": len(prov) == 100 and all(e.get("synthetic") is True and e.get("frames_edited", 0) > 0 for e in prov) and "is_synthetic" not in info["synthetic"]["features"],
         "mixed_flag": int(flag.sum()) == info["synthetic"]["total_frames"] and int((flag == 0).sum()) == info["source"]["total_frames"],
         "same_cameras": cams["source"] == cams["synthetic"] == cams["mixed"] and len(cams["source"]) == 3, "same_state_action": len(set(sa.values())) == 1,
         "fps_30": all(i["fps"] == 30 for i in info.values())}
    res[t] = {"pass": all(c.values()), **c, "cameras": sorted(cams["source"]), "frames": {k: i["total_frames"] for k, i in info.items()}}
    print(t, "PASS" if res[t]["pass"] else "FAIL", {k: v for k, v in c.items() if not v} or "")
old = json.loads((H / "check.json").read_text()) if (H / "check.json").exists() else {}
(H / "check.json").write_text(json.dumps({**old, **res}, indent=1))
