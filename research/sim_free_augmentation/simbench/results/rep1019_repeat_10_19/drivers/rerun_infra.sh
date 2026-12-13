#!/bin/bash
# REP-1019 infrastructure rerun (PROTOCOL amendment 02:10): tasks whose setup recon was killed by the run's own 42G memory cap. Once only.
E=/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/rep1019; cd $E
while systemctl --user is-active --quiet rep1019; do sleep 60; done
export QG='{"step": 12, "ghost_thr": 30.0, "object_thr": 0.126, "leftover_thr": 400, "frames_rule": "all", "leftover_frames": "f0"}'
for t in blocks_ranking_rgb blocks_ranking_size; do
  mkdir -p $E/infra_first_attempt; mv $E/setup/setup_$t $E/infra_first_attempt/setup_$t; mv $E/run/$t $E/infra_first_attempt/run_$t
  t0=$(date +%s)
  SFAGEN_SAM2_SLOTS=1 SFAGEN_SAM2_PRIORITY=1 SFAGEN_CRITICAL_NICE=10 OPENCV_FOR_THREADS_NUM=3 SFAGEN_LOCK_DIR=/tmp/sfagen_locks_rep1019 SFAGEN_CUDA_BLOCKING_SYNC=1 OMP_WAIT_POLICY=PASSIVE W=10 bash $E/setup_task.sh $t >> $E/logs/setup_driver.log 2>&1
  echo "$t INFRA-RERUN setup rc $? $(( $(date +%s) - t0 )) s $(date +%H:%M)" >> $E/status.txt
  bash $E/gen_task.sh $t >> $E/driver.log 2>&1; echo "$t INFRA-RERUN done $(date +%H:%M)" >> $E/status.txt
done
F=/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/final_strict
cd /home/stanley/Stanley_ws/lerobot_openarm_v13rc/research/sim_free_augmentation/sfagen
P="env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B -W ignore"
CUDA_VISIBLE_DEVICES=1 $P tools/setup_score.py $E/setup $F/rig_results.json $E/no_truth.json blocks_ranking_rgb blocks_ranking_size >> $E/score.log 2>&1
cd $E; $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python gate.py > gate.log 2>&1; $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python summarize.py > summary.log 2>&1
echo "INFRA-RERUN ALLDONE $(date +%F_%H:%M)" >> status.txt
