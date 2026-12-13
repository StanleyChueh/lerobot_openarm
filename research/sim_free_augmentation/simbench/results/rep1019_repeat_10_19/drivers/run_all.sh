#!/bin/bash
# REP-1019 (PROTOCOL.md): release sfagen-v1.3-rc on RoboTwin-50 source episodes 10-19. Per task: setup (release S6 settings) then generation (release R67 driver).
export QG='{"step": 12, "ghost_thr": 30.0, "object_thr": 0.126, "leftover_thr": 400, "frames_rule": "all", "leftover_frames": "f0"}'
H=/home/stanley/Stanley_ws/lerobot_openarm_simbench; R=$H/artifacts/simbench_runs; E=$R/rep1019; F=$R/final_strict; mkdir -p $E/run $E/logs; cd $E
nvidia-smi --query-compute-apps=timestamp,pid,gpu_uuid,used_memory --format=csv,noheader -l 5 > $E/gpumem.csv & S=$!
TASKS=$(cut -f2 $F/pools.txt | tr ' ' '\n' | sort)
for t in $TASKS; do
  t0=$(date +%s)
  SFAGEN_SAM2_SLOTS=1 SFAGEN_SAM2_PRIORITY=1 SFAGEN_CRITICAL_NICE=10 OPENCV_FOR_THREADS_NUM=3 SFAGEN_LOCK_DIR=/tmp/sfagen_locks_rep1019 SFAGEN_CUDA_BLOCKING_SYNC=1 OMP_WAIT_POLICY=PASSIVE W=10 bash $E/setup_task.sh $t >> $E/logs/setup_driver.log 2>&1
  echo "$t setup rc $? $(( $(date +%s) - t0 )) s $(date +%H:%M)" >> $E/status.txt
  bash $E/gen_task.sh $t >> $E/driver.log 2>&1; echo "$t done $(date +%H:%M)" >> $E/status.txt
done
cd /home/stanley/Stanley_ws/lerobot_openarm_v13rc/research/sim_free_augmentation/sfagen
P="env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B -W ignore"
for chunk in $(echo $TASKS | xargs -n 10 | tr ' ' ','); do
  CUDA_VISIBLE_DEVICES=1 $P tools/setup_score.py $E/setup $F/rig_results.json $E/no_truth.json ${chunk//,/ } >> $E/score.log 2>&1 || echo "score CRASH $chunk" >> $E/status.txt
done
cd $E; CUDA_VISIBLE_DEVICES= $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python gate.py > gate.log 2>&1
$HOME/Stanley_ws/lerobot_openarm/.venv/bin/python summarize.py > summary.log 2>&1
kill $S; echo ALLDONE $(date +%F_%H:%M) >> status.txt
