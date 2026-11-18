"""Derive an R08 general-clearance config from any existing sfagen config (task- and embodiment-agnostic).

Usage: general_clearance_config.py BASE.yaml OUT.yaml WORK_DIR [--attachments-from CFG.yaml] [--ungate NAME ...]
Only the frozen clearance policy, the work dir and optional robot add-ons change; everything else is the base config.
"""
import argparse
from pathlib import Path

import yaml

POLICY = dict(free_m=0.02, two_edge_m=0.002, skip_gripper_internal=True, holder_hand=True,
              sources_collision_free=True, validate_attachments=True,
              approach_window=True)  # Amendment 1 (2026-11-19)

ap = argparse.ArgumentParser()
ap.add_argument("base"); ap.add_argument("out"); ap.add_argument("work_dir")
ap.add_argument("--attachments-from"); ap.add_argument("--ungate", nargs="*", default=[])
a = ap.parse_args()
base = Path(a.base).resolve()
cfg = yaml.safe_load(base.read_text())
if a.attachments_from:
    cfg["robot"]["collision_attachments"] = yaml.safe_load(Path(a.attachments_from).read_text())["robot"]["collision_attachments"]
names = {x["name"] for x in cfg["robot"].get("collision_attachments", [])}
if set(a.ungate) - names:
    raise SystemExit(f"unknown attachments: {sorted(set(a.ungate) - names)}")
for x in cfg["robot"].get("collision_attachments", []):
    x.pop("gate", None)
    if x["name"] in a.ungate:
        x["gate"] = False
checks = cfg.setdefault("checks", {})
checks.pop("skip_collision_links", None)  # substring rule that hid arm-body pairs; ignored under urdf_adjacent anyway
checks.pop("body_clearance_m", None)
checks.update(collision_pairs="urdf_adjacent", swept_clearance=dict(POLICY))
cfg.setdefault("plan", {})["clearance_repair"] = True
cfg["work_dir"] = str(Path(a.work_dir).resolve())
cfg["derived_from"] = dict(config=str(base), tool="simbench/tools/general_clearance_config.py")
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(yaml.safe_dump(cfg, sort_keys=False))
print(a.out)
