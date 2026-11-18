"""Fixed-camera contour ICP for encoder zero offsets. Candidate corrections stay outside the dataset."""
import json
import time

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from . import mesh
from .recon import Recon


def _edge(mask):
    return mask & ~cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)


def _sample(ctx, device):
    frames = []
    for e in ctx.episodes():
        rec = Recon(ctx, e, device)
        for j in np.unique(np.linspace(3, rec.T - 4, 12).astype(int)):
            objects = np.zeros((rec.H, rec.W), np.uint8)
            for k in range(len(rec.objects)):
                objects |= rec.masks[f'obj{k}'][j]
            blocked = cv2.dilate(objects, np.ones((11, 11), np.uint8)) > 0
            blocked[:4] = blocked[-4:] = blocked[:, :4] = blocked[:, -4:] = True
            edges = {s: np.column_stack(np.nonzero(_edge(rec.masks[s][j] > 0))[::-1]) for s in rec.arms}
            frames.append(dict(e=int(e), j=int(j), q={s: rec.gv[s][j].copy() for s in rec.arms},
                               g={s: float(x[j]) for s, x in rec.grip_v.items()}, blocked=blocked,
                               edges={s: cKDTree(x) for s, x in edges.items()}, rgb=rec.F[j].copy()))
        geom = rec.G
        del rec
    return geom, frames


def _pairs(geom, cam, frames, arm, offsets):
    side = np.array(geom.side + [''])
    rows = []
    for f in frames:
        q = {s: x + offsets[s] for s, x in f['q'].items()}
        wp = geom.world(geom.placements(q, f['g']))
        _, lab, pt = mesh.splat(wp, geom.gid, cam, dev=geom.dev)
        mask = (side[lab.cpu().numpy()] == arm).astype(np.uint8)
        closed = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        outlines, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        boundary = np.zeros_like(mask)
        cv2.drawContours(boundary, outlines, -1, 1, 1)
        pt = pt.cpu().numpy()
        ys, xs = np.nonzero((boundary > 0) & (mask > 0) & ~f['blocked'] & (pt >= 0))
        xy = np.column_stack((xs, ys)); tree = f['edges'][arm]
        if not len(xy) or not tree.n:
            raise ValueError(f"No scoreable contour: arm {arm}, episode {f['e']}, frame {f['j']}")
        dist, match = tree.query(xy)
        ids = pt[ys,xs]
        _, depth = cam.project(wp[ids].cpu().numpy())
        target = tree.data[match]
        metric = depth * np.linalg.norm((xy - target) / np.diag(cam.K)[:2], axis=1)
        rows.append((f, xy, ids, target, dist, metric))
    return rows


def _fit(geom, cam, frames, arm, offsets):
    local = geom.local.cpu().numpy()
    group = geom.gid.cpu().numpy()
    for tau in (40, 30, 20, 15, 10, 7, 5, 3):
        matches = []
        for f, _, ids, targets, dist, _ in _pairs(geom, cam, frames, arm, offsets):
            keep = np.flatnonzero(dist <= tau)
            if not len(keep):
                continue
            keep = keep[np.linspace(0, len(keep)-1, min(300, len(keep))).astype(int)]
            selected = ids[keep]
            matches.append((f, local[selected], group[selected], targets[keep]))
        if sum(len(x) for _,x,_,_ in matches) < 50:
            raise ValueError('Insufficient contour correspondences for joint offset fit')

        def residual(x):
            errors = []
            for f, p, g, target in matches:
                q = {s: qs + (x if s == arm else offsets[s]) for s, qs in f['q'].items()}
                pose = geom.placements(q, f['g'])[g]
                world = np.einsum('nij,nj->ni', pose[:,:3,:3], p) + pose[:,:3,3]
                errors.append((cam.project(world)[0] - target).ravel())
            return np.concatenate(errors)
        offsets[arm] = least_squares(residual, offsets[arm], bounds=(-0.15,0.15), loss='soft_l1',
                                     f_scale=3, max_nfev=25).x


def run(ctx, device, log=print):
    started = time.monotonic()
    fitted = ctx.cfg['calibration']['fit_joint_offsets']
    if not isinstance(fitted, list) or not fitted or not set(fitted) <= set(ctx.robot.arms):
        raise ValueError('fit_joint_offsets must name one or more configured arms')
    geom, frames = _sample(ctx, device)
    train = [f for f in frames if f['e'] % 2 == 0]
    val = [f for f in frames if f['e'] % 2 == 1]
    if not train or not val:
        raise ValueError('Joint calibration needs separate even and odd source episodes')
    offsets = {s: np.zeros(len(ctx.robot.sidx[s])) for s in ctx.robot.arms}
    evidence = {}

    def evaluate(label):
        evidence[label] = {}
        panels = {f['e']: f for f in val}
        output = {e:f['rgb'].copy() for e,f in panels.items()}
        for s in ctx.robot.arms:
            samples = _pairs(geom, ctx.cam, val, s, offsets)
            per_frame = [dict(episode=f['e'],frame=f['j'],mean_px=float(d.mean()),n=len(d))
                         for f, _, _, _, d, _ in samples]
            means = [np.mean([r['mean_px'] for r in per_frame if r['episode']==e]) for e in sorted(panels)]
            residual = np.concatenate([r[-1] for r in samples])
            evidence[label][s] = dict(mean_px=float(np.mean(means)),p95_m=float(np.percentile(residual,95)),
                                      frames=per_frame)
            for f, xy, _, _, _, _ in samples:
                if f is panels[f['e']]:
                    im = output[f['e']]
                    observed = f['edges'][s].data.astype(int)
                    im[observed[:,1],observed[:,0]] = [0,245,110]
                    im[xy[:,1],xy[:,0]] = [255,80,40]
        for e, im in output.items():
            cv2.imwrite(str(ctx.work / f"joint_{label}_ep{e}_f{panels[e]['j']}.jpg"),
                        cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
    evaluate('before')
    for s in fitted:
        _fit(geom, ctx.cam, train, s, offsets)
    evaluate('after')
    gains = {s:evidence['before'][s]['mean_px'] - evidence['after'][s]['mean_px'] for s in ctx.robot.arms}
    report = dict(candidate_joint_offsets={s:(x + np.asarray(ctx.robot.cfg['arms'][s].get('joint_offsets', 0))).tolist()
                                            for s,x in offsets.items()},fitted_arms=fitted,
                  heldout_gain_px=gains,contour_gate=bool(all(gains[s] > 1 for s in fitted)),adopted=False,
                  fit_episodes=sorted({f['e'] for f in train}),heldout_episodes=sorted({f['e'] for f in val}),
                  heldout=evidence,elapsed_s=time.monotonic()-started)
    (ctx.work/'joint_offset_fit.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    log(f'Joint offsets held-out gain in pixels: {gains}; adoption also requires real-demo model check')
    return report
