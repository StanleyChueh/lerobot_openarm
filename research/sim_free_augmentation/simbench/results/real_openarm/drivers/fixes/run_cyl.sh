#!/bin/bash
# CYL diagnostic: setup with the cylinder proxy (run_cyl/), then the F1 shifts from demo 8 (cyl/gen/).
F=/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/real_openarm
ENVS="SFAGEN_SAM2_SLOTS=1 SFAGEN_SAM2_PRIORITY=1 SFAGEN_CRITICAL_NICE=10 OPENCV_FOR_THREADS_NUM=3 SFAGEN_LOCK_DIR=/tmp/sfagen_locks_real SFAGEN_CUDA_BLOCKING_SYNC=1 OMP_WAIT_POLICY=PASSIVE"
PY="env -u PYTHONPATH CUDA_VISIBLE_DEVICES= $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -W ignore"
mkdir -p $F/cyl/gen/run
env $ENVS OUT=run_cyl W=10 bash $F/cyl/run_final_task_cyl.sh pringles_v01 > $F/cyl/setup.log 2>&1; echo "setup $? $(date +%H:%M)" >> $F/cyl/status.txt
$PY $F/cyl/targets.py >> $F/cyl/status.txt 2>&1 || exit 1
export QG='{"step": 12, "ghost_thr": 30.0, "object_thr": 0.126, "leftover_thr": 400, "frames_rule": "all", "leftover_frames": "f0"}'
cd $F/cyl/gen && bash $F/cyl/e2e_task_cyl.sh pringles_v01 >> driver.log 2>&1; echo "ALLDONE $(date +%H:%M)" >> $F/cyl/status.txt
