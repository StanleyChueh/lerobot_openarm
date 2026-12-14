#!/bin/bash
# package each finished task (source/synthetic/mixed) + pre-push check, as tasks complete; ends after ALLDONE
E=/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/p04_a2; cd $E; PY="env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B"
while true; do
  fin=$(grep -q ALLDONE status.txt && echo 1)
  for d in run/*/; do t=$(basename $d)
    [ -f $d/e2e_times.json ] && [ ! -d hub/$t ] || continue
    $PY package_task.py $t $E/run /home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_data/robotwin_unseen $E/hub > logs/package_$t.log 2>&1 && $PY check_hub.py $t >> logs/package_$t.log 2>&1
    echo "$t packaged rc $? $(grep -o 'PASS\|FAIL' logs/package_$t.log | tail -1) $(date +%H:%M)" >> status.txt
  done
  [ -n "$fin" ] && break; sleep 60
done
echo "PACKAGEDONE $(date +%H:%M)" >> status.txt
