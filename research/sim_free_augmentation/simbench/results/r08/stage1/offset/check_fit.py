"""Standalone synthetic-coordinate sanity check (uses the existing CPU toy-robot fixture)."""
import sys
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial import cKDTree

root = Path(sys.argv[1])
sys.path[:0] = [str(root), str(root / 'tests')]
from test_mask_repair import cam, make, mesh, Robot
from sfagen.joint_calibration import _edge, _fit, _pairs

robot = Robot(make('jaw'))
G = mesh.Geometry(robot, 'cpu', spacing=.003)
camera = cam(320)
true = np.array([.08, -.06, .09])
frames = []
for j, posture in enumerate(([.2,-.3,.25],[-.4,.5,.1],[.6,.2,-.3],[-.1,-.6,.5])):
    q = np.array(posture)
    points = G.world(G.placements({'A':q+true},{'A':1.}))
    lab = mesh.splat(points,G.gid,camera,dev='cpu')[1].numpy()
    mask = (np.array(G.side + [''])[lab] == 'A').astype(np.uint8)
    visible = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    p = np.column_stack(np.nonzero(_edge(visible.astype(bool)))[::-1])
    frames.append(dict(e=0,j=j,q={'A':q},g={'A':1.},edges={'A':cKDTree(p)},blocked=np.zeros_like(mask,bool)))
off = {'A':np.zeros(3)}
def error():
    return np.mean([np.mean(row[-2]) for row in _pairs(G,camera,frames,'A',off)])
baseline = error()
_fit(G,camera,frames,'A',off)
after = error()
print('Synthetic contour mean before/after (px)',baseline,after,'joint offsets',off['A'])
assert after < 0.55*baseline and np.all(np.abs(off['A']) <= .15)
