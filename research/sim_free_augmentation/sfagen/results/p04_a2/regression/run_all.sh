#!/bin/bash
# Amendment 2 regression: the 18 p16 R-list tasks, REP-1019 gate (N=10, in-pipeline quality gate + post-hoc ghost check, wall <= 900 s)
export QG='{"step": 12, "ghost_thr": 30.0, "object_thr": 0.126, "leftover_thr": 400, "frames_rule": "all", "leftover_frames": "f0"}'
export SFAGEN_LOCK_DIR=/tmp/sfagen_locks_a2regr; D=$(dirname $(readlink -f $0))
for t in adjust_bottle shake_bottle shake_bottle_horizontally place_cans_plasticbox move_can_pot pick_dual_bottles pick_diverse_bottles place_empty_cup grab_roller stack_bowls_two stack_blocks_two stack_blocks_three blocks_ranking_rgb handover_block place_phone_stand move_playingcard_away rotate_qrcode beat_block_hammer; do
  bash $D/gen_task.sh $t
done
cd $D && env -u PYTHONPATH -u LD_LIBRARY_PATH $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B gate.py > gate.log 2>&1
echo DONE >> $D/status.txt
