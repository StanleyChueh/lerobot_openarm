#!/usr/bin/env bash
# R11 stage 2: generate + render the fill configs (configs/robotwin/r11/<task>_<group>_fill.yaml) of one task, in order.
# Usage: r11_fill.sh TASK GPU RUN_DIR
set -uo pipefail
T=$1; G=$2; RUN=$(realpath "$3"); HERE=$(cd "$(dirname "$0")/.." && pwd); SF=$HERE/../sfagen; L=$RUN/logs
PY="env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$G OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B"
cd $SF
for c in $HERE/configs/robotwin/r11/${T}_*_fill.yaml; do n=$(basename $c .yaml)
  $PY -m sfagen generate $c --device cuda:0 > $L/generate_$n.log 2>&1 && $PY -m sfagen render $c --device cuda:0 > $L/render_$n.log 2>&1
  echo "$n exit $?" >> $L/status.txt
done
echo "fill $T done" >> $L/status.txt
