"""Shorten the OpenArm gripper slide (rail) in hand.stl to the measured length.

The CAD rail in hand.stl reaches |y| = 84.1 mm from the hand centre, while a fully-open finger's outer edge reaches 77.1 mm
(URDF finger stroke 44 mm). On the real robot the rail is about as long as the fully-open gripper (user measurement,
2026-11-19: ~1 mm shorter). This clamps every vertex beyond HALF_MM along the rail axis (mesh y, mm) to +-HALF_MM and
recomputes facet normals; nothing else in the mesh lies beyond 41 mm, so only the rail ends move.
Usage: fix_gripper_slide.py IN_hand.stl OUT_hand.stl HALF_MM"""
import struct, sys

import numpy as np


def read(path):
    b = open(path, "rb").read(); n = struct.unpack("<I", b[80:84])[0]
    rec = np.frombuffer(b[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    assert len(b) == 84 + 50 * n, "not a binary STL"
    return b[:80], rec.copy()


def write(path, header, rec):
    v = rec["v"].astype(np.float64); n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    rec["n"] = (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    open(path, "wb").write(header + struct.pack("<I", len(rec)) + rec.tobytes())


if __name__ == "__main__":
    src, dst, half = sys.argv[1], sys.argv[2], float(sys.argv[3])
    header, rec = read(src); y = rec["v"][..., 1]
    moved = np.abs(y) > half; before = float(np.abs(y).max())
    assert np.allclose(np.abs(y[np.abs(y) > 41.5]), before, atol=1e-3), "unexpected geometry beyond 41.5 mm (only the rail ends may be there)"
    rec["v"][..., 1] = np.clip(y, -half, half)
    write(dst, header, rec)
    print(f"{src}: rail half-length {before:.1f} -> {half:.1f} mm; {int(moved.sum())} vertex entries moved; {len(rec)} facets")
