"""R24 same-object test, kinematic part (setup_all50/PROTOCOL.md). A new grasp by arm s at close c may be the object of the
other arm o instead of a new object:
  coupled  o holds it at c, does not open within HANDOVER frames, both stay closed >= MIN_FRAMES, both TCPs move >= MIN_MOVE
           and the offset of TCP_s in TCP_o's frame drifts <= MAX_DRIFT x that common motion (one rigid object, two hands);
  regrasp  o let go at r < c, nothing was grasped in between, and TCP_s(c) is within MAX_DIST of TCP_o(r) (set down, picked up).
Kinematics alone cannot decide (two bottles lifted in parallel look coupled; a basket next to a released object looks like a
regrasp), so recon confirms each candidate with the frame-0 image (Recon._resolve_same_object)."""
import numpy as np

HANDOVER, MIN_FRAMES, MIN_MOVE, MAX_DRIFT, MAX_DIST = 60, 15, 0.03, 0.5, 0.15


def candidate(ev, tcp, s, c, n):
    """(kind, other arm) for the close of arm s at frame c; kind in {'coupled', 'regrasp', None}.
    ev: gripper events per arm (Robot.gripper_events); tcp: {arm: (n, 4, 4) TCP poses per state frame}."""
    for o in (a for a in ev if a != s):
        lc = max([x for x in ev[o]["closes"] if x <= c], default=None); lo = max([x for x in ev[o]["opens"] if x <= c], default=-1)
        if lc is not None and lc > lo:                                   # o holds something at c
            nxt = [x for x in ev[o]["opens"] if x > c]
            if nxt and nxt[0] - c <= HANDOVER:                           # hand-over: the existing rule
                continue
            b = min([x for x in ev[s]["opens"] if x > c] + nxt + [n])
            if b - c < MIN_FRAMES:
                continue
            A, B = tcp[o][c:b], tcp[s][c:b]
            m = min(np.linalg.norm(X[:, :3, 3] - X[0, :3, 3], axis=1).max() for X in (A, B))
            rel = np.einsum("tij,tj->ti", np.linalg.inv(A), np.c_[B[:, :3, 3], np.ones(len(B))])[:, :3]
            if m >= MIN_MOVE and np.linalg.norm(rel - np.median(rel, 0), axis=1).max() <= MAX_DRIFT * m:
                return "coupled", o
        else:
            r = max([x for x in ev[o]["opens"] if x < c], default=None)
            if r is None or any(r < x < c for a in ev for x in ev[a]["closes"]):
                continue
            if np.linalg.norm(tcp[s][c, :3, 3] - tcp[o][r, :3, 3]) <= MAX_DIST:
                return "regrasp", o
    return None, None
