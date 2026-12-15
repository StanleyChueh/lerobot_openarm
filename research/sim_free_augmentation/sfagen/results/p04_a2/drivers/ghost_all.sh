#!/bin/bash
# post-hoc ghost audit (Amendment 3 check) on the final renders of every task; CPU only, 2 tasks in parallel, 6 threads each.
# e2e_ghost_cached.py = p04_policy/e2e_ghost.py with Recon cached per source demo (validated identical on adjust_bottle: 100/100 values).
E=/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/p04_a2; PY="env -u PYTHONPATH -u LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B"
ls -d $E/run/*/ | while read d; do t=$(basename $d); [ -f $d/ghost_check.json ] || echo $t; done | xargs -P 2 -I{} bash -c "$PY $E/e2e_ghost_cached.py $E/run/{} >> $E/status.txt 2> $E/logs/{}.ghost.log"
flock $E/.table.lock bash -c "$PY $E/progress.py > /dev/null 2>> $E/logs/table.err"; echo "GHOSTDONE $(date +%F_%H:%M)" >> $E/status.txt
