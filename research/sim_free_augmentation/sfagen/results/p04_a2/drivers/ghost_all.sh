#!/bin/bash
# post-hoc ghost audit (Amendment 3 check) on the final renders of every task, after ALLDONE; 3 tasks in parallel, CPU only.
E=/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/p04_a2; PY="env -u PYTHONPATH -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B"
until grep -q ALLDONE $E/status.txt; do sleep 60; done
ls -d $E/run/*/ | while read d; do t=$(basename $d); [ -f $d/ghost_check.json ] || echo $t; done | xargs -P 3 -I{} bash -c "$PY /home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/p04_policy/e2e_ghost.py $E/run/{} >> $E/status.txt 2> $E/logs/{}.ghost.log"
flock $E/.table.lock bash -c "$PY $E/progress.py > /dev/null 2>> $E/logs/table.err"; echo "GHOSTDONE $(date +%F_%H:%M)" >> $E/status.txt
