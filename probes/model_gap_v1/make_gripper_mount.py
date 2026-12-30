"""Meshes for the parts between J8 and the fingers that openarm_bimanual_calibrated.urdf leaves out: the black printed bracket and
its rail (gripper_bracket.stl, replaces hand.stl) and, per finger, the slider block, adapter plate and rod pin (gripper_slider*.stl).
Units mm, axes of the openarm_*_hand link; slider meshes are centred on y = 0 with their z still measured from the hand.
Sizes: read off the user's 2026-12-30 photos (camera pose solved on link7's screws and rims, about 2 mm); rail position, screw
pattern and plate outline follow Enactic's openarm_description parallel_link CAD (Apache-2.0).
Usage: env -u PYTHONPATH ~/miniforge3/envs/foundationpose/bin/python probes/model_gap_v1/make_gripper_mount.py <meshes dir>"""
import sys
from pathlib import Path

import numpy as np, trimesh
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

PLATE_LEN = 26.8  # adapter plate along the rail
FRONT, SLOPE = 25.04, -np.tan(0.08727)  # its front touches the finger's base plate, which the URDF tilts 5 deg (finger 10 mm forward)


def slab(shape, z0, z1):
    parts = getattr(shape, "geoms", [shape]); out = [trimesh.creation.extrude_polygon(p, z1 - z0) for p in parts]
    for m in out: m.apply_translation([0, 0, z0])
    return out


def along(axis, poly, a, b):  # extrude a (u, z) outline along x or y from a to b
    m = trimesh.creation.extrude_polygon(poly, b - a); m.apply_translation([0, 0, a])
    M = np.eye(4); M[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]] if axis == "x" else [[-1, 0, 0], [0, 0, 1], [0, 1, 0]]
    m.apply_transform(M); return m


def bracket():
    bar = box(-5, -40, 5, 40); plate = unary_union([Point(0, 0).buffer(28.5, 48), bar]).buffer(8).buffer(-8)  # rounded inner corners
    parts = slab(plate.difference(Point(0, 0).buffer(18, 48)), -5.6, -2.6)
    for s in (1, -1):  # arm from the motor face to the rail, back corner cut, then the hook around the slider's outer end
        parts.append(along("x", Polygon([(s * y, z) for y, z in ((24, -5.6), (81, -5.6), (84.3, -2.3), (84.3, 21.4), (81, 21.4), (81, 9), (24, 9))]), -5, 5))
    screws = [(0, 25), (0, -25)] + [(x, y) for x in (-21.65, 21.65) for y in (-12.5, 12.5)]
    parts += [m for x, y in screws[2:] for m in slab(Point(x, y).buffer(2.75), -2.6, 0.4)]
    holes = unary_union([Point(0, y).buffer(1.75) for y in range(-60, 61, 20)])
    parts += slab(box(-4.5, -77.5, 4.5, 77.5).difference(holes), 9, 11) + slab(box(-3.7, -77.5, 3.7, 77.5).difference(holes), 11, 13) + slab(box(-4.5, -77.5, 4.5, 77.5).difference(holes), 13, 15.5)
    return trimesh.util.concatenate(parts)


def slider():  # for the +y finger of the right hand: pin on the -x side; the left hand is its mirror image
    h = PLATE_LEN / 2
    block = Polygon([(-10, 10.5), (-10, 19), (10, 19), (10, 10.5), (4.9, 10.5), (4.9, 16), (-4.9, 16), (-4.9, 10.5)])
    plate = Polygon([(-h, 19), (h, 19), (h, FRONT + SLOPE * h), (-h, FRONT - SLOPE * h)])
    parts = [along("y", block, -h, h), along("x", plate, -30.5, 10)] + slab(Point(-18.6, 0).buffer(6), 11, 19) + slab(Point(-18.6, 0).buffer(4), 7, 11)
    return trimesh.util.concatenate(parts)


if __name__ == "__main__":
    out = Path(sys.argv[1]); R, L = slider(), slider(); L.apply_transform(np.diag([-1.0, 1, 1, 1])); L.fix_normals()
    for name, m in (("gripper_bracket", bracket()), ("gripper_slider_right", R), ("gripper_slider_left", L)):
        assert all(b.is_watertight and b.volume > 0 for b in m.split(only_watertight=False)), name
        m.export(out / f"{name}.stl"); print(name, m.bounds.round(1).tolist(), len(m.faces), "faces")
