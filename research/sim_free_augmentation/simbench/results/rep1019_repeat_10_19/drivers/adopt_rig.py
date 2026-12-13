"""Adopt the rig's derived camera products into one task's strict autoconfig output (final strict run, R58 + amendment 1).
F/rig = the rig calibration (rig_calib output of the rig's pool 0). For every cfg_*.yaml in SETUP: camera block = the pooled
prior rig_calib calibrated (shared by all its staged cfgs), work_dir/calibration.json = the rig result (params7 relative to
that prior); lowest_arm.json is left to the config's own demos (computed lazily). The rig plane (if derived yet) is copied as
rig_plane.json; the wrist focal from wrist.json (R54) is written into wrist_cameras.yaml.
Usage: adopt_rig.py F TASK SETUP [--first-episode]"""
import json, shutil, subprocess, sys
from pathlib import Path
import yaml

F, task, O = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); first = "--first-episode" in sys.argv
SF = Path("/home/stanley/Stanley_ws/lerobot_openarm_v13rc/research/sim_free_augmentation/sfagen")
rig = F / "rig"; cams = {json.dumps(yaml.safe_load(p.read_text())["camera"], sort_keys=True) for p in rig.glob("setup_*/cfg.yaml")}
if len(cams) != 1 or not (rig / "calibration.json").exists():
    raise SystemExit(f"{rig}: need one shared prior camera ({len(cams)} found) and calibration.json")
cam = json.loads(cams.pop()); cal = json.loads((rig / "calibration.json").read_text())
if not cal.get("adopted", True):
    raise SystemExit(f"{rig}: calibration not adopted")
for cf in sorted(O.glob("cfg_*.yaml")):
    c = yaml.safe_load(cf.read_text()); c["camera"] = cam
    if first:                                         # rig-plane pre-pass: one demo per config
        c["source"]["episodes"] = [c["source"]["episodes"][0]] if c["source"].get("episodes", "all") != "all" else [0]
    cf.write_text(yaml.safe_dump(c, sort_keys=False)); w = Path(c["work_dir"]); w.mkdir(parents=True, exist_ok=True)
    shutil.copy2(rig / "calibration.json", w / "calibration.json")
    (w / "lowest_arm.json").unlink(missing_ok=True)   # episodes may differ (pre-pass): recomputed from this config's demos
    if (F / "rig_plane.json").exists() and not first:
        shutil.copy2(F / "rig_plane.json", w / "rig_plane.json")
if (F / "wrist.json").exists():
    subprocess.run([sys.executable, str(SF / "tools/set_wrist_intrinsics.py"), str(F / "wrist.json"), str(O / "wrist_cameras.yaml")], check=True)
print(json.dumps({"task": task, "configs": len(list(O.glob('cfg_*.yaml'))), "rig": str(rig.resolve()), "rig_plane": (F / "rig_plane.json").exists(), "wrist": (F / "wrist.json").exists()}))
