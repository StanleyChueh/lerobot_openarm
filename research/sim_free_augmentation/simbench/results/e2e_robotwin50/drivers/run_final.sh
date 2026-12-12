#!/bin/bash
# Final strict run (final_strict/PROTOCOL.md R58). Inputs: the URDF + the 50 RoboTwin datasets (RGB + joint states).
# Every derived product is made here; the camera truth file is read only for reports. Stages are skipped when their
# output exists; heavy stages run one after another (run this script as ONE capped unit, nothing else heavy beside it).
H=/home/stanley/Stanley_ws/lerobot_openarm_simbench; R=$H/artifacts/simbench_runs; F=$R/final_strict; D=$H/artifacts/simbench_data
A=$D/rt_assets/embodiments/aloha-agilex/urdf; SF=$H/research/sim_free_augmentation/sfagen
P="env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONUNBUFFERED=1 $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B -W ignore"
TR=$H/research/sim_free_augmentation/simbench/results/r13/aloha_camera_truth.json      # report only
st() { echo -e "$1\t$2\t$(date '+%m-%d %H:%M')" >> $F/status.tsv; }
now() { date +%s; }
cd $SF; mkdir -p $F/logs $F/prep
# S0 rigs + pools from the dataset metadata and the URDF
[ -f $F/pools.txt ] || { $P tools/derive_rigs.py $F/pools.txt $A/arx5_sfagen.urdf $(ls -d $D/robotwin_all50/*/ | sed 's#/$##') > $F/logs/S0.log 2>&1; st S0 $?; }
TASKS=$(cut -f2 $F/pools.txt | tr ' ' '\n' | sort)
# S1 strict autoconfig per task (camera prior from URDF + joint states; no camera, no simulator config)
for t in $TASKS; do [ -f $F/prep/setup_$t/autoconfig.json ] || { CUDA_VISIBLE_DEVICES= nice -n 10 $P -m sfagen.autoconfig $D/robotwin_all50/$t $A/arx5_sfagen.urdf $F/prep/setup_$t --package-dir $A --strict-inputs --task-name $t > $F/logs/S1_$t.log 2>&1 || st "S1 $t" CRASH; }; done; st S1 done
# S2 rig camera: pooled camera prior + rig_calib (focal grid + focal fit, R53b) on the rig's pool 0 = one calibration per rig
# (R16); pools 1-4 are a cross-check only (calibgen_strict), not pipeline cost. shortcut: one rig; loop per rig when a second appears
[ "$(cut -f1 $F/pools.txt | cut -d_ -f1 | sort -u | wc -l)" = 1 ] || { st S2 "STOP: >1 rig"; exit 1; }
if [ ! -f $F/rig/rig_calib.json ]; then
  read -r pool tasks < <(head -1 $F/pools.txt); C=$(for t in $tasks; do ls $F/prep/setup_$t/cfg_*.yaml; done); T0=$(now)
  CUDA_VISIBLE_DEVICES= $P -m sfagen.camera_prior $C > $F/logs/S2_prior.log 2>&1 || { st S2 "CRASH prior"; exit 1; }
  $P -m sfagen.rig_calib $F/out_$pool $C --workers 4 --gpus 0,1 --truth $TR --set intrinsics=fit,focal_grid=5 > $F/logs/S2_calib.log 2>&1; rc=$?
  echo -e "rig\t$(( $(now) - T0 ))\t50" >> $F/rig_seconds.tsv; st S2 $rc; [ $rc = 0 ] || exit 1; ln -sfn out_$pool $F/rig
fi
# S3 wrist cameras (R54): moving demos of the whole rig, first config of every task
[ -f $F/wrist.json ] || { T0=$(now); $P -m sfagen.wrist_calib $F/wrist.json $(for t in $TASKS; do ls $F/prep/setup_$t/cfg_*.yaml | head -1; done) --demos 12 --truth-fx 717.284 > $F/logs/S3.log 2>&1; rc=$?
  echo -e "wrist\t$(( $(now) - T0 ))\t50" >> $F/rig_seconds.tsv; st S3 $rc; }
# S5 rig table plane: first episode of every config of every 5th task (sorted), no plane, then the median free-fit bottom
if [ ! -f $F/rig_plane.json ]; then
  T0=$(now); SAMPLE=$(echo "$TASKS" | awk 'NR % 5 == 1')
  SFAGEN_SAM2_SLOTS=1 SFAGEN_SAM2_PRIORITY=1 SFAGEN_CRITICAL_NICE=10 OPENCV_FOR_THREADS_NUM=3 SFAGEN_LOCK_DIR=/tmp/sfagen_locks_final SFAGEN_CUDA_BLOCKING_SYNC=1 OMP_WAIT_POLICY=PASSIVE OUT=planepass FIRSTEP=--first-episode W=10 bash $F/run_final_task.sh $SAMPLE > $F/logs/S5.log 2>&1
  $P tools/rig_table.py $F/rig_plane.json $(for t in $SAMPLE; do echo $F/planepass/setup_$t; done) >> $F/logs/S5.log 2>&1; rc=$?
  echo -e "plane\t$(( $(now) - T0 ))\t50" >> $F/rig_seconds.tsv; st S5 $rc
fi
# S6 every task's setup, one task at a time (W=10), with the derived camera, wrist focal and rig plane
SFAGEN_SAM2_SLOTS=1 SFAGEN_SAM2_PRIORITY=1 SFAGEN_CRITICAL_NICE=10 OPENCV_FOR_THREADS_NUM=3 SFAGEN_LOCK_DIR=/tmp/sfagen_locks_final SFAGEN_CUDA_BLOCKING_SYNC=1 OMP_WAIT_POLICY=PASSIVE OUT=run W=10 bash $F/run_final_task.sh $TASKS > $F/logs/S6.log 2>&1; st S6 $?
# S7 score G1-G6 (setup_score.py): rig share = (S2 + S3 + S5 wall) / 50 tasks, every task one pool "pool_rig"
python3 -c "
import json; s = sum(float(l.split('\t')[1]) for l in open('$F/rig_seconds.tsv') if l.strip())
t = sorted(x for l in open('$F/pools.txt') for x in l.split('\t')[1].split())
json.dump({'pools': {'pool_rig': {'tasks': t, 's_per_task': round(s / len(t), 1), 'rig_seconds': s}}}, open('$F/rig_results.json', 'w'))"
for chunk in $(echo $TASKS | tr ' ' '\n' | paste -sd' ' | xargs -n 10 | tr ' ' ','); do
  CUDA_VISIBLE_DEVICES=1 $P tools/setup_score.py $F/run $F/rig_results.json $R/r17_object_v2/truth_aloha_v2.json ${chunk//,/ } >> $F/score.log 2>&1 || st S7 "CRASH $chunk"
done; st S7 done
echo ALLDONE >> $F/status.tsv
