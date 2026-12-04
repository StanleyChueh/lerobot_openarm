#!/usr/bin/env bash
# R12: generate + render every group of each task (configs/robotwin/r12), then select Q=2 in the spawn area, build,
# verify and package (r11_package.sh with CFG_SUB=r12). Group dirs start from the R11 recon cache and rig files.
# Usage: r12_task.sh GPU RUN_DIR OUT_ROOT TASK...
set -uo pipefail
G=$1; RUN=$(realpath -m "$2"); OUT=$3; shift 3; HERE=$(cd "$(dirname "$0")/.." && pwd); SF=$HERE/../sfagen; C=$HERE/configs/robotwin
R11=$(cd $HERE/../../.. && pwd)/artifacts/simbench_runs/r11_robotwin_even; L=$RUN/logs; mkdir -p $L
PY="env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$G OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B"
for T in "$@"; do ok=1
  for cfg in $C/r12/${T}_*.yaml; do g=$(basename $cfg .yaml); g=${g#${T}_}; W=$RUN/$T/$g
    if [ ! -d $W ]; then mkdir -p $W; src=$(realpath $R11/$T/$g); cp -r $src/cache $W/cache; cp $src/calibration.json $src/table_height.json $src/lowest_arm.json $W/; fi
    (cd $SF && $PY -m sfagen generate $cfg --device cuda:0 > $L/generate_${T}_$g.log 2>&1 && $PY -m sfagen render $cfg --device cuda:0 > $L/render_${T}_$g.log 2>&1)
    r=$?; echo "$T $g generate+render exit $r" >> $L/status.txt; [ $r = 0 ] || ok=0
  done
  [ $ok = 1 ] && { CFG_SUB=r12 TAG=r12 bash $HERE/tools/r11_package.sh $T $G $RUN $OUT && echo "package $T done" >> $L/status.txt || echo "package $T FAILED" >> $L/status.txt; }
done
