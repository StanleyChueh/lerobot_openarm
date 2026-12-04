"""R12 configs: v04 generation (pipeline v1) with three registered changes, nothing else:
  1. same speed, longer allowed: fixed_duration off; only the moved segments are stretched (clocks [local], scales 1.0-3.0
     step 0.1); the planner takes the smallest stretch whose joint speed/accel stay within the existing 1.25x/1.5x limits
     and whose moved-arm TCP speed stays within the existing speed_similarity band [0.8, 1.25] x the source;
  2. no fixed move cap: targets are the task's own spawn area (2 per 3 cm arena cell, inside the area), each tried from
     its 4 nearest source demos; reach is limited only by IK, joint limits and the checks (max_shift_m 1.0 = no cap);
  3. robot-pair collision certificate (R08 swept, all non-adjacent link pairs incl. same-arm, between frames) with each
     pair's margin = min(R08 margin, closest the source demos come - 1 mm); object pairs off (image-footprint proxies are
     2-3x too large, results/r12/cert_failures); no clearance repair.
Usage: r12_configs.py TASK RUN_DIR   (writes configs/robotwin/r12/<task>_<group>.yaml, work_dir RUN_DIR/<task>/<group>)"""
import copy, sys
from pathlib import Path

import numpy as np, yaml

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import r11_arena as A  # noqa: E402

POLICY = dict(free_m=0.02, two_edge_m=0.002, skip_gripper_internal=True, holder_hand=True, sources_collision_free=True,
              validate_attachments=True, approach_window=True)  # frozen R08 policy (general_clearance_config.py)


def targets(task):
    """2 points per arena cell: the in-area 5 mm samples nearest to centre -+ (7.5, 7.5) mm."""
    a = A.A["tasks"][task]; lo = np.min(a["boxes"], 0)[:, 0]; hi = np.max(a["boxes"], 0)[:, 1]
    g = np.stack(np.meshgrid(*[np.arange(l, h + 1e-9, .005) for l, h in zip(lo, hi)]), -1).reshape(-1, 2)
    P = A.to_robot(g[A.inside(task, g)]); cells = np.array([A.cell(p) for p in P]); out = []
    for c in A.arena_cells(task):
        S = P[(cells == c).all(1)]; ctr = np.array(c) * A.STEP
        for o in ((-.0075, -.0075), (.0075, .0075)):
            p = S[np.argmin(np.linalg.norm(S - (ctr + o), axis=1))]
            if not any(np.allclose(p, q) for q in out):
                out.append(p)
    return [[round(float(x), 4) for x in p] for p in out]


def main():
    task, run = sys.argv[1], Path(sys.argv[2]).resolve(); T = targets(task); (A.C / "r12").mkdir(exist_ok=True)
    for g in A.groups(task):
        cfg = yaml.safe_load((A.C / f"{task}_{g}.yaml").read_text()); f = copy.deepcopy(cfg)
        f["work_dir"] = str(run / task / g)
        ot = {**cfg["variations"]["object_targets"], "positions_xy_m": T, "max_shift_m": 1.0, "nearest_sources": 4,
              "time_scales": [round(1 + .1 * i, 1) for i in range(21)], "clocks": ["local"]}
        f["variations"] = {"object_targets": ot}
        ck = f.setdefault("checks", {}); ck.pop("skip_collision_links", None)
        ck.update(fixed_duration=False, collision_pairs="urdf_adjacent", swept_clearance={**POLICY, "source_margins": True, "object_pairs": False})
        assert ck.get("speed_similarity") == [0.8, 1.25], ck.get("speed_similarity")  # existing band, unchanged
        f.setdefault("plan", {})["clearance_repair"] = False
        f["r12"] = dict(derived_from=f"configs/robotwin/{task}_{g}.yaml", tool="simbench/tools/r12_configs.py", targets=len(T))
        (A.C / "r12" / f"{task}_{g}.yaml").write_text(yaml.safe_dump(f, sort_keys=False))
        print(task, g, "targets", len(T))


if __name__ == "__main__":
    main()
