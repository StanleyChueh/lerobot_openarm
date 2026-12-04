#!/usr/bin/env bash
# R11 stage 3 for one task: arena cells -> Q=2 even selection inside the arena (balanced_select.py --arena) ->
# build + verify every group export (main lattice groups and _fill groups) -> package source / synthetic / mixed.
# Usage: r11_package.sh TASK GPU RUN_DIR OUT_ROOT     (reuses an existing selection; refuses existing OUT_ROOT/TASK)
set -euo pipefail
T=$1; G=$2; RUN=$(realpath "$3"); OUT=$(realpath -m "$4"); HERE=$(cd "$(dirname "$0")/.." && pwd); SF=$HERE/../sfagen; C=${CFG_ROOT:-$HERE/configs/robotwin}; export SFAGEN_RT_CONFIGS=$C; L=$RUN/logs  # R13: CFG_ROOT
WT=$(cd $HERE/../../.. && pwd); SRC=${SRC_ROOT:-$WT/artifacts/simbench_data/robotwin_pilot}  # package_task.py appends TASK
PY="env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$G OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B"
cd $SF
G1=$(ls $C | sed -n "s/^${T}_\(.*\)\.yaml$/\1/p" | grep -v '^base$' | head -1)
if [ ! -f $RUN/$T/selection.json ]; then  # an existing selection (and its exports) is reused as is, e.g. after r11_rerender.py
$PY $HERE/tools/r11_arena.py cells $T $RUN/$T/arena_cells.json > $L/select_$T.log 2>&1
$PY $HERE/tools/r11_arena.py coverage $T $RUN/$T 2 >> $L/select_$T.log 2>&1
$PY $HERE/tools/balanced_select.py $RUN/$T $C/${T}_$G1.yaml Q=2 --arena $RUN/$T/arena_cells.json >> $L/select_$T.log 2>&1
fi
for W in $RUN/$T/*_export; do g=$(basename $W _export)
  [ -n "$(ls $W/body)" ] || { echo "no selected episodes in $T/$g" >> $L/build_${T}_$g.log; continue; }
  cfg=$C/${T}_$g.yaml; [ -f $cfg ] || cfg=$C/r11/${T}_$g.yaml; [ -n "${CFG_SUB:-}" ] && cfg=$C/$CFG_SUB/${T}_$g.yaml  # R12: CFG_SUB=r12
  $PY -m sfagen build $cfg --work-dir $W --device cuda:0 --repo-id local/robotwin_${T}_${g}_${TAG:-r11} > $L/build_${T}_$g.log 2>&1
  $PY -m sfagen verify $cfg --work-dir $W > $L/verify_${T}_$g.log 2>&1 || echo "verify failed $T $g" >> $L/status.txt
done
$PY $HERE/tools/package_task.py $T $RUN $SRC $OUT > $L/package_$T.log 2>&1
echo "package $T done" >> $L/status.txt
