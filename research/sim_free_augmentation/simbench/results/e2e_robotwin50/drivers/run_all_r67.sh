#!/bin/bash
# R67 (PROTOCOL 2026-12-12 02:40 + 03:05): Fix A (fast.py finish frees planning GPU state) on shake x2 + controls, then put_bottles_dustbin setup + gen.
export QG='{"step": 12, "ghost_thr": 30.0, "object_thr": 0.126, "leftover_thr": 400, "frames_rule": "all", "leftover_frames": "f0"}'
R=/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs; E=$R/r67oom; F=$R/final_strict; cd $E
nvidia-smi --query-compute-apps=timestamp,pid,gpu_uuid,used_memory --format=csv,noheader -l 2 > $E/gpumem.csv & S=$!
for t in shake_bottle shake_bottle_horizontally stack_blocks_three click_bell; do bash e2e_task.sh $t >> driver.log 2>&1; echo "$t done $(date +%H:%M)" >> status.txt; done
# dustbin: registered setup (run_final_task.sh defaults, W=5) alone, new OUT dir, then the registered setup score
t0=$(date +%s)
SFAGEN_SAM2_SLOTS=1 SFAGEN_SAM2_PRIORITY=1 SFAGEN_CRITICAL_NICE=10 OPENCV_FOR_THREADS_NUM=3 SFAGEN_LOCK_DIR=/tmp/sfagen_locks_r67 SFAGEN_CUDA_BLOCKING_SYNC=1 OMP_WAIT_POLICY=PASSIVE OUT=run_r67 bash $F/run_final_task.sh put_bottles_dustbin > $E/logs/dustbin_setup.log 2>&1
echo "put_bottles_dustbin setup rc $? wall $(( $(date +%s) - t0 )) s $(date +%H:%M)" >> status.txt
cd /home/stanley/Stanley_ws/lerobot_openarm_simbench/research/sim_free_augmentation/sfagen
CUDA_VISIBLE_DEVICES=1 env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B -W ignore tools/setup_score.py $F/run_r67 $F/rig_results.json $R/r17_object_v2/truth_aloha_v2.json put_bottles_dustbin > $E/logs/dustbin_score.log 2>&1
echo "put_bottles_dustbin score rc $?" >> $E/status.txt
cd $E; SRC=$F/run_r67 bash e2e_task.sh put_bottles_dustbin >> driver.log 2>&1; echo "put_bottles_dustbin done $(date +%H:%M)" >> status.txt
CUDA_VISIBLE_DEVICES= $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python gate.py > gate.log 2>&1
kill $S; echo ALLDONE >> status.txt
