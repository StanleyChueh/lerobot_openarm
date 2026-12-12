"""R65 object-integrity check, task-agnostic. A target-object pixel that the render did not fill with real object pixels
(warped / borrowed / atlas) is a defect only if its proxy point is real object surface. A proxy point counts as NOT object
(proxy overhang: the fitted box/mesh is larger than the object) when the source demo saw it, unoccluded, on non-object
pixels more often than on its object (z-test against the proxy depth, same proxy label), with >= 2 such observations.
Points never seen unoccluded stay object (unknown surface = possible tear)."""
import numpy as np, torch

REAL = (2, 3, 6)   # render provenance: warped, borrowed, atlas


def point_evidence(R, idx, step=6):
    """Per proxy point index in idx: (# frames seen on its own object category, # frames seen on non-object pixels)."""
    idx = torch.as_tensor(idx, device=R.dev); labs = R.gid[idx]; cat = R.cat_of_t[labs]
    n_obj = torch.zeros(len(idx), device=R.dev); n_emp = torch.zeros(len(idx), device=R.dev)
    for j in range(0, R.rec.T, step):
        S = R.lookup_state(j); uv, z = R.project(R.world(S["Ms"], sub=idx))
        ui, vi = uv[:, 0].round().long(), uv[:, 1].round().long()
        inb = (ui >= 0) & (ui < R.W) & (vi >= 0) & (vi < R.H) & (z > 0.05); ui, vi = ui.clamp(0, R.W - 1), vi.clamp(0, R.H - 1)
        vis = inb & ((z - S["depth"][vi, ui]).abs() < 0.015) & (S["lab"][vi, ui] == labs)
        c = S["cat"][vi, ui].long(); n_obj += (vis & (c == cat)).float(); n_emp += (vis & (c < 0)).float()
    return n_obj.cpu().numpy(), n_emp.cpu().numpy()


def overhang_points(n_obj, n_emp):
    return (n_emp >= 2) & (n_emp > n_obj)


def object_miss(R, cache=None):
    """After R.render(): (o_miss2, miss mask, overhang mask) for the last frame. o_miss2 = real-surface target object px not
    filled by real pixels / real-surface target object px. cache: dict reused across frames of one Renderer."""
    _, objpx = R.last_tm; pt = R.last_pt.cpu().numpy(); prov = R.last_prov
    ids = np.unique(pt[objpx & (pt >= 0)])
    cache = {} if cache is None else cache
    new = [i for i in ids if i not in cache]
    if new:
        a, b = point_evidence(R, np.array(new)); cache.update(zip(new, overhang_points(a, b)))
    ov_ids = np.array([i for i in ids if cache[i]], dtype=np.int64)
    over = objpx & np.isin(pt, ov_ids)
    real = objpx & ~over; miss = real & ~np.isin(prov, REAL)
    return float(miss.sum() / max(1, real.sum())), miss, over
