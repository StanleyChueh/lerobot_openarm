#!/bin/bash
# per-task post step (own unit, outside the p04a2gen cost cgroup): rebuild cost.md + progress.md. The post-hoc ghost audit runs
# for all tasks after generation (ghost_all.sh, user decision 2026-12-14 22:50); it never changes the data.
E=/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/p04_a2; t=$1; PY="env -u PYTHONPATH -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B"
flock $E/.table.lock bash -c "$PY $E/cost_summary.py > /dev/null 2>> $E/logs/table.err; $PY $E/progress.py > /dev/null 2>> $E/logs/table.err"
echo "$t table $(date +%H:%M)" >> $E/status.txt
