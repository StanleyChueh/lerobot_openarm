from pathlib import Path
import json, yaml, shutil, sys
here = Path(__file__).resolve().parent
root = Path(sys.argv[1])
work = here / 'work'
(work/'cache').mkdir(parents=True, exist_ok=True)
cfg_path = root / 'research/sim_free_augmentation/simbench/configs/r06/openarm_F.yaml'
cfg = yaml.safe_load(cfg_path.read_text())
src = Path(cfg['work_dir'])
assert src != work and not any(a.get('joint_offsets') for a in cfg['robot']['arms'].values())
for name in ('calibration.json', 'lowest_arm.json','table_height.json'):
    shutil.copy2(src/name, work/name)
for path in sorted((src/'cache').glob('*.npz')):
    dest = work/'cache'/path.name
    if not dest.exists():
        dest.symlink_to(path.resolve())
cfg['calibration']['fit_joint_offsets']=['R']
cfg['work_dir']=str(work)
(here/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
