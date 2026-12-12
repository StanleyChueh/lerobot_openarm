#!/bin/bash
# F1 C3: Pringles setup with --handover-ties (run_f1/), then N=10 from demos 0 and 8 (f1/gen/), same flags/QG as gen100.
F=/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/real_openarm
ENVS="SFAGEN_SAM2_SLOTS=1 SFAGEN_SAM2_PRIORITY=1 SFAGEN_CRITICAL_NICE=10 OPENCV_FOR_THREADS_NUM=3 SFAGEN_LOCK_DIR=/tmp/sfagen_locks_real SFAGEN_CUDA_BLOCKING_SYNC=1 OMP_WAIT_POLICY=PASSIVE"
mkdir -p $F/f1/gen/run
env $ENVS OUT=run_f1 W=10 bash $F/f1/run_final_task_f1.sh pringles_v01 > $F/f1/setup.log 2>&1; echo "setup $? $(date +%H:%M)" >> $F/f1/status.txt
export QG='{"step": 12, "ghost_thr": 30.0, "object_thr": 0.126, "leftover_thr": 400, "frames_rule": "all", "leftover_frames": "f0"}'
cd $F/f1/gen && bash $F/f1/e2e_task_f1.sh pringles_v01 >> driver.log 2>&1; echo "ALLDONE $(date +%H:%M)" >> $F/f1/status.txt
