#!/bin/bash
# OpenArm rig A (pringles_v01 + insertbattery_v03): run_final.sh (RoboTwin final strict, drivers/ in e2e_robotwin50) with only paths,
# URDF and dataset changed + the registered small-rig plane rule (PROTOCOL.md 2026-12-12). S3 wrist calibration deferred (before render).
H=/home/stanley/Stanley_ws/lerobot_openarm_simbench; R=$H/artifacts/simbench_runs; F=$R/real_openarm; D=$F/data_rigA
A=$H/artifacts/simbench_data/openarm_assets_3f7deda/openarm_csl_description; U=$A/openarm_bimanual_calibrated.urdf; SF=$H/research/sim_free_augmentation/sfagen
P="env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONUNBUFFERED=1 $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B -W ignore"
st() { echo -e "$1\t$2\t$(date '+%m-%d %H:%M:%S')" >> $F/status.tsv; }
now() { date +%s; }
ENVS="SFAGEN_SAM2_SLOTS=1 SFAGEN_SAM2_PRIORITY=1 SFAGEN_CRITICAL_NICE=10 OPENCV_FOR_THREADS_NUM=3 SFAGEN_LOCK_DIR=/tmp/sfagen_locks_real SFAGEN_CUDA_BLOCKING_SYNC=1 OMP_WAIT_POLICY=PASSIVE"
cd $SF; mkdir -p $F/logs $F/prep
[ -f $F/pools.txt ] || { $P tools/derive_rigs.py $F/pools.txt $U $(ls -d $D/*/ | sed 's#/$##') > $F/logs/S0.log 2>&1; st S0 $?; }
TASKS=$(cut -f2 $F/pools.txt | tr ' ' '\n' | sort)
for t in $TASKS; do [ -f $F/prep/setup_$t/autoconfig.json ] || { CUDA_VISIBLE_DEVICES= $P -m sfagen.autoconfig $D/$t $U $F/prep/setup_$t --package-dir $A --strict-inputs --task-name $t > $F/logs/S1_$t.log 2>&1; st "S1 $t" $?; }; done
[ "$(cut -f1 $F/pools.txt | cut -d_ -f1 | sort -u | wc -l)" = 1 ] || { st S2 "STOP: >1 rig"; exit 1; }
if [ ! -f $F/rig/rig_calib.json ]; then
  read -r pool tasks < <(head -1 $F/pools.txt); C=$(for t in $TASKS; do ls $F/prep/setup_$t/cfg_*.yaml; done); T0=$(now)   # small rig: all tasks of the rig in the calibration pool
  CUDA_VISIBLE_DEVICES= $P -m sfagen.camera_prior $C > $F/logs/S2_prior.log 2>&1 || { st S2 "CRASH prior"; exit 1; }
  $P -m sfagen.rig_calib $F/out_$pool $C --workers 4 --gpus 0,1 --set intrinsics=fit,focal_grid=5 > $F/logs/S2_calib.log 2>&1; rc=$?
  echo -e "rig\t$(( $(now) - T0 ))\t$(echo $TASKS | wc -w)" >> $F/rig_seconds.tsv; st S2 $rc; [ $rc = 0 ] || exit 1; ln -sfn out_$pool $F/rig
fi
# S5 small-rig plane rule (registered): < 10 tasks in the rig -> every episode of every task (RoboTwin's 50-task rig is unchanged)
if [ ! -f $F/rig_plane.json ]; then
  T0=$(now); env $ENVS OUT=planepass W=10 bash $F/run_final_task.sh $TASKS > $F/logs/S5.log 2>&1
  $P tools/rig_table.py $F/rig_plane.json $(for t in $TASKS; do echo $F/planepass/setup_$t; done) >> $F/logs/S5.log 2>&1; rc=$?
  echo -e "plane\t$(( $(now) - T0 ))\t$(echo $TASKS | wc -w)" >> $F/rig_seconds.tsv; st S5 $rc
fi
env $ENVS OUT=run W=10 bash $F/run_final_task.sh $TASKS > $F/logs/S6.log 2>&1; st S6 $?
python3 -c "
import json; s = sum(float(l.split('\t')[1]) for l in open('$F/rig_seconds.tsv') if l.strip())
t = sorted(x for l in open('$F/pools.txt') for x in l.split('\t')[1].split())
json.dump({'pools': {'pool_rig': {'tasks': t, 's_per_task': round(s / len(t), 1), 'rig_seconds': s}}}, open('$F/rig_results.json', 'w'))"
CUDA_VISIBLE_DEVICES=1 $P tools/setup_score.py $F/run $F/rig_results.json $R/r17_object_v2/truth_aloha_v2.json $TASKS >> $F/score.log 2>&1; st S7 $?
echo ALLDONE >> $F/status.tsv
