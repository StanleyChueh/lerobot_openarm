#!/bin/bash
# Rerun one task's setup alone (R58 incident rule) with CPU / GPU / memory logs, then rescore it. Usage: rerun_task.sh TASK
UNIT=${UNIT:-rerun}; H=/home/stanley/Stanley_ws/lerobot_openarm_simbench; R=$H/artifacts/simbench_runs; F=$R/final_strict; t=$1; M=$F/monitor_$t; mkdir -p $M
P="env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONUNBUFFERED=1 $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B -W ignore"
[ -d $F/run/setup_$t ] && mv $F/run/setup_$t $F/run/setup_${t}_invalid_$(date +%H%M)
vmstat -t 5 > $M/vmstat.log 2>&1 & A=$!
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 5 > $M/gpu.log 2>&1 & B=$!
( while true; do echo "$(date +%T) $(cat /sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/$UNIT.service/memory.current 2>/dev/null)"; sleep 5; done ) > $M/mem.log & C=$!
SFAGEN_SAM2_SLOTS=1 SFAGEN_SAM2_PRIORITY=1 SFAGEN_CRITICAL_NICE=10 OPENCV_FOR_THREADS_NUM=3 SFAGEN_LOCK_DIR=/tmp/sfagen_locks_final SFAGEN_CUDA_BLOCKING_SYNC=1 OMP_WAIT_POLICY=PASSIVE OUT=run W=10 bash $F/run_final_task.sh $t > $M/task.log 2>&1
kill $A $B $C
cd $H/research/sim_free_augmentation/sfagen; CUDA_VISIBLE_DEVICES=1 $P tools/setup_score.py $F/run $F/rig_results.json $R/r17_object_v2/truth_aloha_v2.json $t >> $F/score_rerun.log 2>&1
echo "DONE $t" >> $M/task.log
