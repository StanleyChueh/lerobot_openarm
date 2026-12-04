import json, sys; from pathlib import Path
import cv2, numpy as np
SB=Path.home()/"Stanley_ws/lerobot_openarm_simbench/research/sim_free_augmentation/simbench"; sys.path.insert(0,str(SB.parent/"sfagen"))
from sfagen.context import Context; from sfagen.camera import Camera
name, truth, out = sys.argv[1], sys.argv[2], sys.argv[3]
ctx=Context(str(SB/f"configs/r15/{name}.yaml")); tj=json.loads(Path(truth).read_text()); T=Camera({"intrinsics":tj["intrinsics"],"extrinsics":tj})
e=ctx.episodes()[0]; S,_=ctx.src.arrays(e); F=ctx.src.decode(ctx.src.body,e); tiles=[]
for k in np.linspace(0,len(S)-1,8).astype(int):
    img=np.ascontiguousarray(F[k]); sp=ctx.robot.split(S[k][None]); ctx.robot.fk({s:sp[s][0] for s in ctx.robot.arms})
    for n,s,P in ctx.robot.link_points():
        uv,z=T.project(P)
        if (z>0).all(): cv2.polylines(img,[cv2.convexHull(uv.astype(np.float32)).astype(np.int32)],True,(40,200,60) if s=="L" else (230,120,0) if s=="R" else (120,120,120),1,cv2.LINE_AA)
    cv2.putText(img,str(k),(4,14),0,0.45,(0,0,0),1); tiles.append(img)
cv2.imwrite(out,cv2.cvtColor(np.vstack([np.hstack(tiles[:4]),np.hstack(tiles[4:])]),cv2.COLOR_RGB2BGR)); print(F.shape, len(S))
