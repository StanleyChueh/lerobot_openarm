"""Plan + replay-check every configured variation for one source episode; writes candidates/ep{E}/{key}.npz + checks.json."""
from __future__ import annotations
import json,hashlib,time
from pathlib import Path
import numpy as np
from . import plan


def variation_list(cfg, rec):
    V = cfg.get("variations", {}); out = []
    if V.get("object_targets"):
        from .target_plan import target_offsets
        out.extend(target_offsets(rec, V["object_targets"]))
    op = V.get("object_position")
    if op:
        for name in op["objects"]:
            for s in op["shifts_cm"]:
                out.append((f"{name}_x{s[0]:+g}_y{s[1]:+g}", "object_position", name, np.array([s[0], s[1], 0.0]) / 100))
    ow = V.get("object_workspace")
    if ow:
        from .workspace_plan import support_targets
        names = [o["name"] for o in rec.objects]
        for name in ow["objects"]:
            D, info, _ = support_targets(rec, names.index(name), cfg.get("checks", {}), ow.get("n_targets", 48), ow.get("grid_step_m", 0.01), ow.get("min_shift_m", 0.02),near_fraction=ow.get("near_fraction",.5),max_shift=ow.get("max_shift_m"))
            rec.info.setdefault("workspace", {})[name] = info
            c0 = info.get("original_centre_xy", [0, 0])
            for d in D:
                out.append((f"{name}_at_x{100 * (c0[0] + d[0]):+.0f}_y{100 * (c0[1] + d[1]):+.0f}", "object_workspace", name, np.asarray(d, float)))
    il = V.get("interaction_location")
    if il and len(rec.arms) > 1:
        for s in il["shifts_cm"]:
            s3 = list(s) + [0.0] * (3 - len(s))
            out.append((f"interact_x{s3[0]:+g}_y{s3[1]:+g}_z{s3[2]:+g}", "interaction_location", None, np.array(s3) / 100))
    for offset in V.get("interaction_timing", {}).get("offsets_frames", []):
        if not isinstance(offset, int) or offset == 0:
            raise ValueError("Timing offsets must be nonzero integer frames")
        out.append((f"timing_{offset:+d}", "interaction_timing", None, np.array([offset, 0, 0], float)))
    keys=[row[0] for row in out]
    if len(keys)!=len(set(keys)):raise ValueError('Variation IDs collide; use distinct shifts and at least a 1 cm workspace grid')
    return out


class EpisodeGenerator:
    """Plan + replay-check of one source episode's variations, one candidate at a time (speed S3: the lazy selector
    evaluates only the candidates it asks for; run_episode evaluates all of them, as before)."""
    def __init__(self, ctx, rec, checker, log=print):
        out = ctx.work / f"candidates/ep{rec.e}"; out.mkdir(parents=True, exist_ok=True); checks = {}
        code={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in Path(__file__).parent.glob('*.py')}
        manifest={'complete':False,'episode':rec.e,'started_unix':time.time(),'source':ctx.cfg['source'],'config':ctx.cfg,
                  'source_state_sha256':hashlib.sha256(rec.state.astype(np.float32).tobytes()).hexdigest(),
                  'source_action_sha256':hashlib.sha256(rec.action.astype(np.float32).tobytes()).hexdigest(),
                  'replay_envelope':checker.env,'code_sha256':code,'camera_calibration':ctx.calib,'lag':rec.lag,
                  'attachment_validity':getattr(checker,'attachment_validity',None),'reconstruction_sha256':hashlib.sha256((ctx.cache_dir/f'recon_ep{rec.e}.npz').read_bytes()).hexdigest()}
        mp=out/'generation_manifest.json';mp.write_text(json.dumps(manifest,indent=1))
        il = ctx.cfg.get("variations", {}).get("interaction_location", {})
        names = [o["name"] for o in rec.objects]
        bs = ctx.cfg.get("plan", {}).get("blend_space", "cartesian")
        # 'cartesian' = v0; 'joint' = R02 joint-space transit; 'joint_fallback' = pipeline v1 (R02 Amendment 2): plan v0 first and
        # only if that candidate fails a gate, try the joint-space blend; keep the v0 record unless the joint one passes.
        assert bs in ("cartesian", "joint", "joint_fallback"), bs
        pa = ctx.cfg.get("plan", {}); ab = bool(pa.get("action_aware_bounds", False))

        def plan_one(fam, obj, d, mode):
            if fam == "interaction_timing":
                from .handover_timing import plan as timing_plan
                return timing_plan(rec, int(d[0]))
            if fam == "object_workspace":
                from .workspace_plan import plan_with_time_scale
                ow = ctx.cfg["variations"].get("object_workspace") or ctx.cfg["variations"].get("object_targets", {})
                sb = checker.cfg.get("speed_similarity") if not checker.cfg.get("fixed_duration") else None  # R12: same speed, longer allowed
                return plan_with_time_scale(rec, names.index(obj), d, checker, tuple(ow.get("time_scales", (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0, 6.0))), ow.get("approach_margin_m", 0.10),
                                            action_bounds=ab, margin=float(pa.get("action_bound_margin_rad", 0.0)), wide=bool(ow.get("wide_blend", False)), blend_space=mode,
                                            clocks=tuple(ow.get("clocks", ("local", "window", "uniform"))), speed_band=tuple(sb) if sb else None)
            if fam == "object_position":
                return plan.f1_plan(rec, names.index(obj), d, ab, mode)
            return plan.f2_plan(rec, d, il.get("d_interact_m", 0.20), il.get("ramp_frames", 45), mode)

        bound = (checker.clearance.fixed_pivot_bound()
                 if pa.get("clearance_repair") and checker.cfg.get("body_clearance_m") is not None else None)
        start = checker.swept_robot.start_failure(rec.state[0]) if getattr(checker, "swept_settings", None) is not None else None
        self.__dict__.update({k: v for k, v in locals().items() if k != "self"})

    def variations(self):
        return variation_list(self.ctx.cfg, self.rec)

    def evaluate(self, key, fam, obj, d):
        ctx, rec, checker, log, out, checks = self.ctx, self.rec, self.checker, self.log, self.out, self.checks
        names, bs, ab, pa, il, bound, start, plan_one = self.names, self.bs, self.ab, self.pa, self.il, self.bound, self.start, self.plan_one
        # The four planners preserve the first state, including fixed-duration handover timing.
        if start and fam in ("interaction_timing", "interaction_location", "object_workspace", "object_position"):
            checks[key] = {"pass": False, "family": fam, "shift_m": d.tolist(),
                           "swept_clearance": {"pass_": False, "failure": start}}
            return checks[key]
        # Every nonidentity variation edits at least one frame. This witness applies at all poses.
        if bound and bound["upper_bound_m"] + 1e-9 < checker.cfg["body_clearance_m"]:
            checks[key] = {"pass": False, "family": fam, "shift_m": d.tolist(),
                           "error": "absolute body margin exceeds a fixed-pivot upper bound",
                           "clearance_bound": bound, "body_clearance_m": checker.cfg["body_clearance_m"]}
            return checks[key]
        mode = "cartesian" if bs == "joint_fallback" else bs
        repair_failures = {}
        def attempt(mode):
            try:
                return plan_one(fam, obj, d, mode)
            except plan.ClearanceFailure as exc:
                repair_failures[mode] = str(exc)
                return None
        c = attempt(mode)
        if fam == "interaction_timing":
            d = np.zeros(3)
        ck = checker.check(rec, c) if c is not None else None
        if bs == "joint_fallback" and fam != "interaction_timing" and not (ck or {}).get("pass", False):
            cj = attempt("joint")
            ckj = checker.check(rec, cj) if cj is not None else None
            if ckj is not None and ckj["pass"]:
                c, ck, mode = cj, ckj, "joint"
        if c is None:
            checks[key] = {"pass": False, "family": fam, "error": repair_failures or "no valid schedule (see plan.py rules)"}; log(rec.e, key, "NO SCHEDULE"); return checks[key]
        if key.startswith(f"{obj}_target_"):
            c["marks"]["target_xy_m"] = (np.asarray(rec.objects[names.index(obj)]["table"])[:2, 3] + d[:2]).tolist()
        ck.update({"family": fam, "object": obj, "shift_m": d.tolist(), "marks": c["marks"], "lead": c["lead"], "t_rejoin": c["t_rejoin"]})
        if bs != "cartesian":
            ck["blend_space"] = mode
        if mode == "joint" and fam != "interaction_timing":
            ck["ik_blend_scope"] = "exact segment only (joint-space blend; exact IK from max(first full-offset frame, t_grasp-15) for object families, the interaction window for F2)"
        checks[key] = ck
        np.savez_compressed(out / f"{key}.npz", state=c["state"].astype(np.float32), action=c["action"].astype(np.float32),
                            w=c["w"], edited=c["edited"], ik_err=c["ik_err"], objects=np.stack(c["objects"]) if c["objects"] else np.zeros((0,)),
                            **{f"q_{s}": c["q"][s] for s in rec.arms}, **({"tau": c["tau"], "ref_state": c["ref_state"].astype(np.float32), "ref_action": c["ref_action"].astype(np.float32)} if "tau" in c else {}),**({"native_offset":c["native_offset"],**{f"native_q_{s}":c["native_q"][s] for s in rec.arms}} if "native_q" in c else {}))
        qg = ctx.cfg.get("render", {}).get("quality_gate")
        if qg and ck["pass"]:   # R65c: render-time defect gate on the saved candidate, so the selector replaces a defective one
            ck["quality"] = self.quality(candidate_dict(rec, ck, np.load(out / f"{key}.npz")), qg); ck["pass"] = ck["quality"]["pass"]
        if ck["pass"] and ck.get("min_mesh_distance_mm", 0) is None:   # R3-4: record-only distances, for passing candidates only
            ck["min_mesh_distance_mm"], ck["source_min_mesh_distance_same_frames_mm"] = checker.min_dist_fields(rec, c)
        log(rec.e, key, "PASS" if ck["pass"] else "FAIL", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in ck.items()
            if k in ("speed_ratio_to_real_max", "accel_ratio_to_real_max", "min_mesh_distance_mm", "min_hand_distance_mm", "ik_pos_err_mm_max")},
            ck.get("placement", {}).get("ok", "-"))
        return checks[key]

    def quality(self, c, qg):
        """R65c: sfagen/quality.py on this candidate with the production renderer (cached per source demo)."""
        from .quality import episode_quality
        from .render import Renderer
        from .render_stage import render_cfg
        if getattr(self, "_qR", None) is None:
            cfg = render_cfg(self.ctx, self.rec); rb = cfg.get("rig_background")
            self._qB = np.load(rb) if rb else None; self._qR = Renderer(self.rec, "cuda:0", cfg)
        return episode_quality(self._qR, self.rec, c, self._qB, qg if isinstance(qg, dict) else None)

    def finish(self, extra=None, order=None):
        """extra: records for candidates that were not evaluated (lazy); order: write checks.json in variation order."""
        ctx, rec, out, manifest, mp = self.ctx, self.rec, self.out, self.manifest, self.mp
        checks = {**self.checks, **{k: v for k, v in (extra or {}).items() if k not in self.checks}}
        if order is not None:
            checks = {k: checks[k] for k in order if k in checks}
        if "workspace" in rec.info:
            (out / "workspace.json").write_text(json.dumps(rec.info["workspace"], indent=1, default=float))
        (out / "checks.json").write_text(json.dumps(checks, indent=1, default=float))
        manifest.update(complete=True,finished_unix=time.time(),candidates=len(checks),passed=sum(v['pass'] for v in checks.values()),
                        candidate_sha256={key:hashlib.sha256((out/f'{key}.npz').read_bytes()).hexdigest() for key in checks if (out/f'{key}.npz').exists()})
        mp.write_text(json.dumps(manifest,indent=1))
        return checks


def run_episode(ctx, rec, checker, log=print):
    g = EpisodeGenerator(ctx, rec, checker, log)
    for key, fam, obj, d in g.variations():
        g.evaluate(key, fam, obj, d)
    return g.finish()


def load_candidate(ctx, rec, key):
    root=ctx.work/f'candidates/ep{rec.e}';mp=root/'generation_manifest.json'
    if mp.exists():
        m=json.loads(mp.read_text())
        if not m['complete']:raise ValueError(f'Generation is incomplete: {root}')
        if hashlib.sha256((root/f'{key}.npz').read_bytes()).hexdigest()!=m['candidate_sha256'][key]:raise ValueError(f'Candidate hash mismatch: {key}')
    z = np.load(root/f'{key}.npz')
    meta=json.loads((ctx.work/f"candidates/ep{rec.e}/checks.json").read_text())[key]
    return candidate_dict(rec, meta, z)


def candidate_dict(rec, meta, z):
    """A candidate as the renderer reads it, from its checks record and saved npz (load_candidate; R65c quality gate)."""
    return {**{k:meta[k] for k in ("family","object","shift_m","marks","lead","t_rejoin")},"moved_arms":(meta["marks"].get("arms") or [rec.objects[[o["name"] for o in rec.objects].index(meta["object"])]["arm"]] if meta["object"] else list(rec.arms)),"state": z["state"].astype(np.float64), "action": z["action"].astype(np.float64), "q": {s: z[f"q_{s}"] for s in rec.arms},
            "objects": list(z["objects"]) if z["objects"].size else [], "edited": z["edited"], "w": z["w"],"ik_err":z["ik_err"],
            **({"tau": z["tau"], "ref_state": z["ref_state"].astype(np.float64), "ref_action": z["ref_action"].astype(np.float64)} if "tau" in z.files else {})}
