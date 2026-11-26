#!/usr/bin/env bash
# R11: re-render stale (older-run) selected episodes of the given tasks with the current code, then package them.
# Usage: r11_rerender_run.sh GPU RUN_DIR OUT_ROOT TASK...
set -uo pipefail
G=$1; RUN=$(realpath "$2"); OUT=$3; shift 3; HERE=$(cd "$(dirname "$0")/.." && pwd); C=$HERE/configs/robotwin; L=$RUN/logs
PY="env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$G OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B"
for T in "$@"; do ok=1
  for W in $RUN/$T/*_export; do g=$(basename $W _export); [ -f $C/${T}_$g.yaml ] || continue   # fill groups are current
    (cd $HERE/../sfagen && $PY $HERE/tools/r11_rerender.py $C/${T}_$g.yaml $W > $L/rerender_${T}_$g.log 2>&1) || { ok=0; echo "rerender $T $g FAILED" >> $L/status.txt; }
  done
  [ $ok = 1 ] && { bash $HERE/tools/r11_package.sh $T $G $RUN $OUT || echo "package $T FAILED" >> $L/status.txt; }
done
