#!/usr/bin/env bash
# R11 stage 1 for one NEW RoboTwin task, v04 method (pipeline v1, same recipe as s1e/s1g): rig (calibrate --search,
# table) -> frozen source positions -> configs -> generate + render the auto target lattice per group.
# Even-arena fill, Q=2 selection and packaging are separate steps (r11_arena.py, r11_fill.sh).
# Usage: r11_task.sh TASK GPU RUN_DIR      (logs in RUN_DIR/logs; refuses an existing task dir)
set -euo pipefail
T=$1; G=$2; RUN=$(realpath -m "$3"); HERE=$(cd "$(dirname "$0")/.." && pwd); SF=$HERE/../sfagen; C=$HERE/configs/robotwin; L=$RUN/logs
PY="env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$G OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B"
[ -e $RUN/$T ] && { echo "$RUN/$T exists" >&2; exit 2; }
mkdir -p $RUN/positions $L; cd $SF
$PY $C/make_configs.py $RUN $RUN/no_positions_yet $T > $L/positions_$T.log 2>&1
$PY -m sfagen calibrate $C/${T}_base.yaml --search --device cuda:0 > $L/calibrate_$T.log 2>&1
$PY -m sfagen table $C/${T}_base.yaml --device cuda:0 > $L/table_$T.log 2>&1
GRPS=$(ls $C | sed -n "s/^${T}_\(.*\)\.yaml$/\1/p" | grep -v '^base$')
$PY $HERE/tools/source_positions.py $RUN/positions/$T.json $(for g in $GRPS; do echo $C/${T}_$g.yaml; done) >> $L/positions_$T.log 2>&1
$PY $C/make_configs.py $RUN $RUN/positions $T >> $L/positions_$T.log 2>&1
for g in $GRPS; do grep -q "work_dir: $RUN/$T/$g\$" $C/${T}_$g.yaml || { echo "config $T/$g not pointing at $RUN" >&2; exit 3; }; done
for g in $GRPS; do
  $PY -m sfagen generate $C/${T}_$g.yaml --device cuda:0 > $L/generate_${T}_$g.log 2>&1
  $PY -m sfagen render $C/${T}_$g.yaml --device cuda:0 > $L/render_${T}_$g.log 2>&1
done
echo "R11 stage1 $T done"
