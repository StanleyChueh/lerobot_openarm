"""Automatic task setup: sfagen configs from a LeRobot dataset + the robot URDF (+ a camera), no hand-written config.

Everything task- or robot-specific is read from the inputs; everything else is the frozen pipeline default
(sfagen/defaults/pipeline.yaml, identical for every robot and task).
  robot      arms = kinematic chains from the root to the links that carry the gripper fingers (prismatic joints, or joints
             named finger/gripper); arm side from the dataset's state names (left_* / right_*) or, without names, from the
             arms' y position; state/action indices by name order (joints in chain order, *_gripper last); tool frame = a frame
             named *tcp* on the arm, else the finger links' parent; finger width = the finger joint's upper limit; gripper
             open/closed raw values = the demos' first-frame value and the opposite extreme.
  cameras    body camera = the image key that is not a wrist camera; wrist cameras = keys containing "wrist", their arm from
             left/right in the key; mount = a URDF frame named *camera* on that arm (SAPIEN / ROS body axes: x forward,
             y left, z up), intrinsics = the head camera's scaled to the wrist image size, lag 0.
  task       per demo, the gripper close/open events of the recorded actions give the grasps; a close by one arm while the
             other holds, followed by the other arm opening within `handover_frames`, is a hand-over (same object).
             Demos are grouped by their grasp pattern (which arm takes the n-th object); one config per group. The moved
             object is the first grasped one. Object proxy = box, sized by the R17 fit (a cylinder proxy needs a radius/length
             the dataset does not give, and the R17 fit refines box proxies only).
  targets    the task's spawn area when known (configs/robotwin/arenas.yaml, R11/R12 rule), else `auto` (lattice within
             max_shift of the source positions).
  camera     --camera JSON/YAML with intrinsics + extrinsics (simulator, measured mount, or an earlier rig calibration);
             --calibration-from copies a rig's calibration.json / table_height.json / lowest_arm.json into the work dirs.
Usage: python -m sfagen.autoconfig DATASET_ROOT URDF OUT_DIR [--package-dir D]... [--camera CAM.yaml] [--calibration-from DIR]
       [--task-name NAME] [--work-root DIR]   -> OUT_DIR/cfg_<group>.yaml, OUT_DIR/cfg.yaml (selection), OUT_DIR/autoconfig.json"""
from __future__ import annotations
import collections, json, re, shutil, sys, time
from pathlib import Path
import numpy as np, yaml

HERE = Path(__file__).resolve().parent


def _model(urdf):
    import pinocchio as pin
    return pin, pin.buildModelFromUrdf(str(urdf))


def robot_section(urdf, package_dirs, info, first_states, all_states, strict=False):
    """arms from the URDF + the dataset's state names; returns (robot cfg, notes)."""
    pin, m = _model(urdf); notes = []
    kind = lambda j: m.joints[j].shortname()  # noqa: E731
    name = lambda j: m.names[j]  # noqa: E731
    finger = [j for j in range(1, m.njoints) if ("Prismatic" in kind(j) or "JointModelP" in kind(j)) or re.search(r"finger|gripper", name(j), re.I)]
    hands = collections.defaultdict(list)
    for j in finger:
        hands[m.parents[j]].append(j)
    arms = []
    for hand_joint, fj in hands.items():
        chain = []; j = hand_joint
        while j > 0:
            if j not in finger and m.nqs[j] == 1:
                chain.append(j)
            j = m.parents[j]
        arms.append({"hand": hand_joint, "fingers": sorted(fj), "chain": chain[::-1]})
    if not arms:
        raise ValueError("no gripper fingers found in the URDF (prismatic or finger/gripper joints)")
    data = m.createData(); pin.forwardKinematics(m, data, pin.neutral(m))
    for a in arms:
        a["y"] = float(data.oMi[a["chain"][0]].translation[1])
    names = (info["features"]["observation.state"].get("names") or [])
    names = list(names.values())[0] if isinstance(names, dict) else list(names)
    dim = info["features"]["observation.state"]["shape"][0]
    sides = sorted(arms, key=lambda a: -a["y"])                    # +y = robot's left (REP 103)
    scale = None                                                    # simulator embodiment metadata (RoboTwin config.yml gripper_scale)
    for d in ([] if strict else list(Path(urdf).resolve().parents)[:3]):   # R53b strict inputs: URDF + dataset only
        if (d / "config.yml").exists():
            sc = (yaml.safe_load((d / "config.yml").read_text()) or {}).get("gripper_scale")
            if sc:
                scale = float(sc[1]); notes.append(f"finger open width <= gripper_scale[1] = {scale} from {d / 'config.yml'}"); break
    labels = ["L", "R"] if len(arms) == 2 else [f"A{i}" for i in range(len(arms))]
    out = {}; idx = 0
    for lab, a in zip(labels, sides):
        n = len(a["chain"])
        if names:
            pref = "left" if lab == "L" else "right" if lab == "R" else None
            own = [i for i, s in enumerate(names) if pref and s.lower().startswith(pref)] if pref else []
            if pref and not own:   # short side prefix: RJ1.pos / L_joint1 (LeRobot OpenArm)
                own = [i for i, s in enumerate(names) if re.match(rf"{lab}(J|_)", s)]
            grip = [i for i in own if "grip" in names[i].lower()]
            if not grip and len(own) == n + 1:
                grip = own[-1:]    # one channel more than the URDF chain = the gripper, listed last
            jnt = [i for i in own if i not in grip]
            if len(jnt) != n or len(grip) != 1:
                raise ValueError(f"arm {lab}: {n} URDF joints but state names give {len(jnt)} joints / {len(grip)} gripper")
            st, gi = jnt, grip[0]
        else:
            st, gi = list(range(idx, idx + n)), idx + n; idx += n + 1; notes.append(f"{lab}: no state names, assumed order")
        g = all_states[:, gi]; lo, hi = float(np.min(g)), float(np.max(g)); op = float(np.median(first_states[:, gi]))   # demos start open
        open_raw, closed_raw = (hi, lo) if abs(op - hi) <= abs(op - lo) else (lo, hi)
        tcp = sorted((f.name for f in m.frames if "tcp" in f.name.lower() and f.type != pin.FrameType.JOINT and f.parentJoint in a["chain"] + [a["hand"]]), key=len)
        tcp = tcp[0] if tcp else [f.name for f in m.frames if f.parentJoint == a["hand"] and f.type == pin.FrameType.BODY][0]
        if "tcp" not in tcp.lower():
            notes.append(f"{lab}: no *tcp* frame, tool frame = {tcp}")
        out[lab] = {"joints": [name(j) for j in a["chain"]], "state_indices": [int(i) for i in st], "tcp_frame": tcp,
                    "gripper": {"state_index": int(gi), "open_raw": round(open_raw, 6), "closed_raw": round(closed_raw, 6),
                                "finger_joints": [name(j) for j in a["fingers"]], "finger_open": round(min(float(m.upperPositionLimit[m.idx_qs[a["fingers"][0]]]), scale if scale is not None else np.inf), 6),
                                "close_threshold": 0.5}}
    if sum(len(v["state_indices"]) + 1 for v in out.values()) != dim:
        raise ValueError(f"state dimension {dim} != arms + grippers {sum(len(v['state_indices']) + 1 for v in out.values())}")
    return {"urdf": str(urdf), "package_dirs": [str(p) for p in package_dirs], "arms": out}, notes, m


def camera_frames(m, arms_cfg, keys):
    """wrist key -> (arm, URDF camera frame on that arm)."""
    out = {}
    for k in keys:
        lab = "L" if "left" in k.lower() else "R" if "right" in k.lower() else None
        if lab is None or lab not in arms_cfg:
            continue
        joints = {m.getJointId(n) for n in arms_cfg[lab]["joints"]}
        cams = [f.name for f in m.frames if "camera" in f.name.lower() and (f.parentJoint in joints or m.parents[f.parentJoint] in joints)]
        if not cams:   # camera on the hand link: frames whose parent joint descends from the arm chain
            def under(j):
                while j > 0:
                    if j in joints:
                        return True
                    j = m.parents[j]
                return False
            cams = [f.name for f in m.frames if "camera" in f.name.lower() and under(f.parentJoint)]
        if cams:
            out[k] = (lab, sorted(cams, key=len)[0])
    return out


def task_structure(robot, episodes, handover_frames=60, tcps=None, cand=None, ties_close_first=False):
    """per demo: ordered objects [(arm, grasp_index)] from the gripper events (time order). A close by arm s while arm o holds
    an object that o releases within `handover_frames` is a hand-over: s carries the same object (not a new one).
    With tcps ({demo: {arm: (T, 4, 4)}}) and a dict `cand`, cand[demo][k] = (j, kind) marks new object k as possibly object j
    of the other arm (R24, sfagen/same_object.py; recon confirms it per demo from the frame-0 image).
    ties_close_first (F1, --handover-ties): a close and an open on the same frame are ordered close first, so a release on the
    frame of the other hand's grasp counts as a hand-over (Pringles demos 0 and 8); by default opens come first."""
    from .same_object import candidate
    pat = {}
    for e, A in episodes.items():
        ev = robot.gripper_events(A)
        seq = sorted([(t, 1, s) for s, d in ev.items() for t in d["closes"]] + [(t, 0, s) for s, d in ev.items() for t in d["opens"]],
                     key=(lambda x: (x[0], -x[1], x[2])) if ties_close_first else None)
        holding, released, objs, count = {}, {}, [], collections.Counter()
        for t, is_close, s in seq:
            if not is_close:
                if s in holding:
                    released[s] = holding.pop(s)
                continue
            gi = count[s]; count[s] += 1; got = None
            for o, k in list(holding.items()):
                nxt = [x for x in ev[o]["opens"] if x > t or (ties_close_first and x == t)]
                if o != s and nxt and nxt[0] - t <= handover_frames:
                    got = k; break
            if got is None:
                objs.append((s, gi)); got = len(objs) - 1
                if tcps is not None and cand is not None:
                    kind, o = candidate(ev, tcps[e], s, t, len(A))
                    j = holding.get(o) if kind == "coupled" else released.get(o) if kind == "regrasp" else None
                    if j is not None:
                        cand.setdefault(e, {})[got] = (j, kind)
            holding[s] = got
        pat[e] = tuple(objs)
    return pat


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv); t0 = time.time()
    opt = lambda k: a[a.index(k) + 1] if k in a else None  # noqa: E731
    opts = lambda k: [a[i + 1] for i, x in enumerate(a) if x == k]  # noqa: E731
    pos = [x for i, x in enumerate(a) if not x.startswith("--") and (i == 0 or not a[i - 1].startswith("--"))]
    root, urdf, out = Path(pos[0]).resolve(), Path(pos[1]).resolve(), Path(pos[2]).resolve(); out.mkdir(parents=True, exist_ok=True)
    info = json.loads((root / "meta/info.json").read_text())
    import pandas as pd
    df = pd.concat(pd.read_parquet(f) for f in sorted((root / "data").glob("*/*.parquet")))
    eps = sorted(df.episode_index.unique().tolist())
    first = np.stack([np.stack(df[df.episode_index == e].sort_values("frame_index")["observation.state"].to_numpy())[0] for e in eps])
    allst = np.stack(df["observation.state"].to_numpy())
    strict = "--strict-inputs" in a                                       # R53b: only URDF + RGB + joint states are read
    if strict and opt("--camera"):
        raise ValueError("--strict-inputs: no --camera (the prior comes from the URDF and the joint states)")
    if strict and "--camera-prior" not in a:
        a.append("--camera-prior")
    rob, notes, m = robot_section(urdf, opts("--package-dir"), info, first, allst, strict=strict)
    from .robot import Robot
    robot = Robot(rob)
    acts = {e: np.stack(df[df.episode_index == e].sort_values("frame_index")["action"].to_numpy()).astype(float) for e in eps}
    sts = {e: np.stack(df[df.episode_index == e].sort_values("frame_index")["observation.state"].to_numpy()).astype(float) for e in eps}
    cand = {}
    pat = task_structure(robot, acts, tcps={e: {s: robot.tcp_from_state(sts[e], s) for s in robot.gripper_events(acts[e])} for e in eps}, cand=cand,
                         ties_close_first="--handover-ties" in a)
    prompt = str(pd.read_parquet(root / "meta/tasks.parquet").index[0])
    shape = "box"
    imgs = [k for k, v in info["features"].items() if v["dtype"] in ("video", "image")]
    wrists = [k for k in imgs if "wrist" in k.lower()]; body = [k for k in imgs if k not in wrists]
    body = next((k for k in body if "high" in k or "head" in k or "top" in k), body[0])
    src = {"repo_id": f"local/{root.parent.name}_{root.name}", "root": str(root), "body_camera": body, "wrist_cameras": wrists}
    cams = camera_frames(m, rob["arms"], wrists)
    src["wrist_camera_arms"] = {k: lab for k, (lab, _) in cams.items()}
    if "observation.eef_pose" in info["features"]:
        src["eef_pose_key"] = "observation.eef_pose"
    D = yaml.safe_load((HERE / "defaults/pipeline.yaml").read_text())
    cam = yaml.safe_load(Path(opt("--camera")).read_text()) if opt("--camera") else None
    if cam and "camera" in cam:
        cam = cam["camera"]
    if cam is None and "--camera-prior" in a:                            # R53b: no camera input, prior from URDF + joint states
        from .camera_prior import prior
        H_, W_ = info["features"][body]["shape"][:2] if info["features"][body]["shape"][-1] == 3 else info["features"][body]["shape"][1:]
        P_ = np.concatenate([robot.tcp_from_state(sts[e][::5], s)[:, :3, 3] for e in eps for s in rob["arms"]])
        cam = prior(m, P_, int(W_), int(H_))
    task = opt("--task-name") or root.name
    arenas = yaml.safe_load((HERE.parent.parent / "simbench/configs/robotwin/arenas.yaml").read_text())["tasks"] if (HERE.parent.parent / "simbench/configs/robotwin/arenas.yaml").exists() else {}
    if task in arenas and not strict:
        sys.path.insert(0, str(HERE.parent.parent / "simbench/tools")); import r12_configs as R12
        positions = R12.targets(task); arena_src = "configs/robotwin/arenas.yaml (task spawn area)"
    else:
        positions = "auto"; arena_src = "auto (lattice within max_shift_m of the source positions)"
    groups = collections.defaultdict(list)
    for e, p in pat.items():
        groups["".join(s for s, _ in p)].append(e)
    work_root = Path(opt("--work-root") or out)
    wmodel = None
    if cams and cam:
        K = cam["intrinsics"]; wm = {}
        for k, (lab, frame) in cams.items():
            H, W = info["features"][k]["shape"][:2] if info["features"][k]["shape"][-1] == 3 else info["features"][k]["shape"][1:]
            sx, sy = W / K["width"], H / K["height"]
            wm[k] = {"arm": lab, "parent_frame": frame, "lag": 0.0, "pos": [0.0, 0.0, 0.0], "R": [[0, 0, 1], [-1, 0, 0], [0, -1, 0]],
                     "intrinsics": {"fx": K["fx"] * sx, "fy": K["fy"] * sy, "cx": K["cx"] * sx, "cy": K["cy"] * sy, "width": int(W), "height": int(H)}}
        wmodel = out / "wrist_cameras.yaml"; wmodel.write_text("# sfagen.autoconfig: URDF camera frames, SAPIEN/ROS body axes, head intrinsics scaled\n" + yaml.safe_dump(wm, sort_keys=False))
    written = {}
    for g, es in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        p = pat[es[0]]
        objs = {f"obj{i}": {"grasped_by": s, "grasp_index": int(gi), "proxy": {"type": shape}} for i, (s, gi) in enumerate(p)}
        for i in range(len(p)):    # R24: a candidate in any demo of the group; recon decides per demo
            votes = collections.Counter(cand[e][i] for e in es if i in cand.get(e, {}))
            if votes:
                (j, kind), _ = votes.most_common(1)[0]; objs[f"obj{i}"]["same_object"] = {"of": f"obj{j}", "kind": kind}
        c = {"source": {**src, "episodes": [int(e) for e in es]}, "robot": rob}
        if cam:
            c["camera"] = cam
        c.update({k: D[k] for k in ("reconstruction", "render", "checks", "calibration")})
        c["reconstruction"]["object_proxy"] = "fit"
        c["objects"] = objs
        c["variations"] = {"object_targets": {"object": "obj0", "positions_xy_m": positions, "source_positions_xy_m": {}, **D["object_targets"]}}
        c["video_encoding"] = D["video_encoding"]; c["plan"] = D["plan"]
        w = work_root / (g or "none"); c["work_dir"] = str(w); w.mkdir(parents=True, exist_ok=True)
        if wmodel:
            c["wrist_cameras_model"] = str(wmodel)
        if opt("--calibration-from"):
            for f in ("calibration.json", "table_height.json", "lowest_arm.json"):
                q = Path(opt("--calibration-from")) / f
                q = q if q.exists() else Path(opt("--calibration-from")) / task / f
                if q.exists():
                    shutil.copy2(q, w / f)
        f = out / f"cfg_{g or 'none'}.yaml"; f.write_text(yaml.safe_dump(c, sort_keys=False)); written[g] = {"config": str(f), "episodes": es, "objects": objs}
    sel = yaml.safe_load(Path(written[max(written, key=lambda g: len(written[g]["episodes"]))]["config"]).read_text())
    sel["source"]["episodes"] = [int(e) for e in eps]; (out / "cfg.yaml").write_text(yaml.safe_dump(sel, sort_keys=False))
    rep = {"seconds": round(time.time() - t0, 2), "dataset": str(root), "urdf": str(urdf), "prompt": prompt, "object_shape": shape, "target_area": arena_src,
           "arms": {k: {kk: v[kk] for kk in ("joints", "state_indices", "tcp_frame")} | {"gripper": v["gripper"]} for k, v in rob["arms"].items()},
           "cameras": {"body": body, "wrist": {k: list(v) for k, v in cams.items()}, "head_camera_given": bool(cam)},
           "groups": {g: {"episodes": v["episodes"], "objects": v["objects"]} for g, v in written.items()}, "notes": notes}
    (out / "autoconfig.json").write_text(json.dumps(rep, indent=1)); print(json.dumps({k: rep[k] for k in ("seconds", "prompt", "object_shape", "target_area", "groups", "notes")}, indent=1))


if __name__ == "__main__":
    main()
