"""Build Stage 1 review figures from the archived v04 distances and pinned source arrays."""
import json, re, sys
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

root=Path(sys.argv[1]); out=Path(sys.argv[2]); out.mkdir(parents=True,exist_ok=True)
sb=root/'research/sim_free_augmentation/simbench'; sf=sb.parent/'sfagen'
sys.path.insert(0,str(sf))
from sfagen.context import Context
from sfagen.robot import Robot
from sfagen.mesh import Geometry
from importlib.util import spec_from_file_location,module_from_spec
spec=spec_from_file_location('mc',sb/'tools/model_check.py'); mc=module_from_spec(spec);spec.loader.exec_module(mc)
base=sb/'results/r08/baseline'; run=root/'artifacts/simbench_runs/r04_openarm'
eval_xy=np.asarray(json.load(open(sf/'results/v02/planned_targets.json'))['eval_xy_m'])
regions=['Front right','Rear right','Rear left','Front left','Middle']
labels=np.repeat(regions,[4,4,3,5,4])
eval_xy=eval_xy[:len(labels)]
v4=json.load(open(run/'all_export/dataset_mixed/meta/sfa_provenance.json'))['episodes']
sel=json.load(open(base/'selection.json'))['selection']
positions={(v['source'],v['key']):v['pos'] for v in sel}
dist={int(i):float(d) for i,d in re.findall(r'^(\d+) .*?\] ([\d.\-]+) ',(base/'body_clearance_v04_mixed.txt').read_text(),re.M)}
assert len(v4)==len(dist)==110
rows=[]
for i,v in enumerate(v4):
    if v['synthetic']:
        xy=np.asarray(positions[(v['source_real_episode'],v['variation'])])
        near=np.linalg.norm(eval_xy-xy,axis=1)
        rows.append(dict(mixed_episode=i,source=v['source_real_episode'],key=v['variation'],pos=xy.tolist(),
                         region=labels[near.argmin()],nearest_eval_m=float(near.min()),right_body_mm=dist[i]))
(out/'v04_histogram_rows.json').write_text(json.dumps(rows,indent=1))
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,'figure.facecolor':'white'})
fig, axes=plt.subplots(1,5,figsize=(12,3.8),sharey=True)
for ax,reg in zip(axes,regions):
    a=np.array([r['right_body_mm'] for r in rows if r['region']==reg])
    ax.hist(a,bins=np.arange(0,51,5),color='#326e85',edgecolor='white')
    ax.set_title(f'{reg}\nv04  n = {len(a)}',fontsize=11);ax.set_xlim(-1,51);ax.set_xticks([0,20,40]);ax.grid(axis='y',alpha=.12)
axes[0].set_ylabel('Synthetic episodes')
fig.suptitle('How close did the v04 right arm come to the body column?',x=.07,ha='left',fontsize=15)
fig.supxlabel('Minimum modeled clearance (mm), every third state frame',y=.13,fontsize=10)
fig.text(.07,.025,'R08 has no selected episodes. Each v04 episode is assigned to its nearest R04 evaluation start. The 177 mm gate covers additional base meshes.',fontsize=9)
fig.subplots_adjust(left=.07,right=.99,top=.72,bottom=.28,wspace=.12)
fig.savefig(out/'clearance_histogram.png',dpi=155);plt.close(fig)
ctx=Context(sb/'configs/r08/openarm_stage1.yaml')
ep=8
candidate=yaml.safe_load((out/'offset_candidate.yaml').read_text())
after=Robot(candidate['robot'])
ctx2=type('C',(),{'robot':after,'cam':ctx.cam})()
S,A=ctx.src.arrays(ep); images=ctx.src.decode(ctx.src.body,ep)
detail=json.load(open(out/'model_after/model_check.json'))['episodes'][str(ep)]['groups']['body']
f=detail['frame']; video_frame=detail['rgb_frame']
fig,ax=plt.subplots(1,2,figsize=(11,4.5))
for axis,c,title in zip(ax,[ctx,ctx2],['Original URDF','Candidate joint offsets']):
    im=mc.overlay(c,c.robot.split(S),f,images[video_frame],Geometry(c.robot, device="cpu",spacing=.002))
    axis.imshow(im);axis.axis('off');axis.set_title(title)
fig.suptitle(f'Real demonstration {ep}, state {f} · same camera and lag-aligned RGB frame {video_frame}',fontsize=15)
fig.text(.5,.015,'Projected visible URDF silhouettes: cyan = right arm, pink = left arm, amber = base. The candidate still places the right finger in contact with the column.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.04,1,.95]);fig.savefig(out/'same_frame.png',dpi=135);plt.close(fig)
ex=min((r for r in rows if r['region']=='Rear left'),key=lambda r:r['nearest_eval_m'])
ep=ex['mixed_episode']
d=pd.read_parquet(run/'all_export/dataset_mixed/data',columns=['episode_index','frame_index','observation.state'])
S=np.stack(d[d.episode_index==ep].sort_values('frame_index')['observation.state'])
sp=ctx.robot.split(S)
r=ctx.robot
r.fk({a:sp[a][0] for a in r.arms})
fig,axes=plt.subplots(1,2,figsize=(10,5))
from scipy.spatial import ConvexHull
for axis,dims in zip(axes,[[0,1],[0,2]]):
    for n,side,P in r.link_points():
        if side=='B':
            cut=P[:,dims]*100; h=ConvexHull(cut)
            axis.fill(*cut[h.vertices].T,color='#7d8792',alpha=.5)
    for a,color in [('R','#11798f'),('L','#ab643c')]:
        xyz=r.tcp_from_state(S,a)[:,:3,3]*100
        axis.plot(*xyz[:,dims].T,color=color,label=a+' TCP',lw=1.8)
        axis.scatter(*xyz[0,dims],s=30,color=color)
    axis.set_aspect('equal',adjustable='datalim')
    axis.set_xlabel('Robot x (cm)');axis.set_ylabel('Robot '+('y' if dims[1]==1 else 'z')+' (cm)')
    axis.grid(alpha=.2)
axes[0].legend(fontsize=9)
fig.suptitle(f'Rear-left v04 example · mixed episode {ep}, source {ex["source"]}',fontsize=15)
fig.text(.5,.02,'Gray = fixed robot geometry. Lines trace recorded-model TCP paths. No R08 trajectory survived for a paired example.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.06,1,.94]);fig.savefig(out/'rear_left_paths.png',dpi=145);plt.close(fig)
print('example',ex,'v04 rounded zero',sum(r['right_body_mm']==0 for r in rows))
