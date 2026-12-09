"""Write the wrist-camera focal estimated from the demos (sfagen.wrist_calib, R54) into autoconfig's wrist_cameras.yaml.
fx = fy = the 'best' trial of each camera; principal point unchanged (image centre). The axis convention autoconfig wrote
is kept: the estimate must have chosen the same one ('ros'), else this stops. Records the source and the R54 gate verdict.
Usage: set_wrist_intrinsics.py WRIST_CALIB_JSON WRIST_CAMERAS_YAML [...]"""
import json, sys
from pathlib import Path
import yaml


def apply(est, model):
    for cam, spec in model.items():
        b = est[cam]["best"]
        if b["convention"] != "ros":   # shortcut: only the convention autoconfig writes is supported; add R swaps if another robot needs it
            raise SystemExit(f"{cam}: estimated convention {b['convention']} != ros written by autoconfig")
        spec["intrinsics"]["fx"] = spec["intrinsics"]["fy"] = float(b["fx"])
        spec["intrinsics_source"] = {"method": "sfagen.wrist_calib (R54)", "heldout_px": b["heldout_px"], "r54_gate_pass": bool(b.get("ok"))}
    return model


if __name__ == "__main__":
    est = json.loads(Path(sys.argv[1]).read_text())
    for f in sys.argv[2:]:
        p = Path(f); txt = p.read_text(); head = "".join(l + "\n" for l in txt.splitlines() if l.startswith("#"))
        p.write_text(head + yaml.safe_dump(apply(est, yaml.safe_load(txt)), sort_keys=False))
