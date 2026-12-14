#!/bin/bash
# P0-4 Amendment 2 regeneration: 100 synthetic episodes per task, code sfagen-v1.4-rc (9bb768f), rule A2=1 (PROTOCOL Amendment 2).
# Ghost check + tables per task run in a separate nice'd unit (post_task.sh) so they overlap the next task and stay out of cost.md.
export QG='{"step": 12, "ghost_thr": 30.0, "object_thr": 0.126, "leftover_thr": 400, "frames_rule": "all", "leftover_frames": "f0"}'
export A2=1 SFAGEN_LOCK_DIR=/tmp/sfagen_locks_p04a2
E=/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/p04_a2; cd $E
TASKS="adjust_bottle lift_pot dump_bin_bigbin beat_block_hammer handover_block pick_dual_bottles open_laptop place_empty_cup press_stapler"
for t in $TASKS; do
  [ -f $E/run/$t/e2e_times.json ] && continue
  E=$E bash $E/gen_task.sh $t >> $E/driver.log 2>&1; echo "$t done $(date +%H:%M)" >> $E/status.txt
  systemd-run --user --unit p04a2post-$t --nice=15 -p MemoryMax=12G bash $E/post_task.sh $t
done
echo ALLDONE $(date +%F_%H:%M) >> $E/status.txt
