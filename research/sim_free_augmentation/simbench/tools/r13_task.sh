#!/usr/bin/env bash
# R13: one RoboTwin task on the dual Franka Panda with the R12 pipeline, no robot-specific code:
# rig (calibrate --search, table) -> frozen source positions -> R12 configs (same speed, longer allowed; spawn-area
# targets, no move cap; robot-pair certificate) -> generate + render per group -> Q=2 selection, build, verify, package.
# Usage: r13_task.sh TASK GPU     (stage-1 run: r13_robotwin_franka; R12 run: r13_robotwin_franka_r12)
set -uo pipefail
T=$1; G=$2; HERE=$(cd "$(dirname "$0")/.." && pwd); SF=$HERE/../sfagen; WT=$(cd $HERE/../../.. && pwd)
C=$HERE/configs/robotwin_franka; RUN=$WT/artifacts/simbench_runs/r13_robotwin_franka; R12=$WT/artifacts/simbench_runs/r13_robotwin_franka_r12
OUT=$WT/artifacts/simbench_data/robotwin_r13_franka; L=$R12/logs; mkdir -p $RUN/positions $RUN/logs $L
export SFAGEN_RT_CONFIGS=$C
PY="env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$G OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B"
st(){ echo "$T $*" >> $L/status.txt; }
cd $SF
$PY $C/make_configs.py $RUN > $RUN/logs/configs_$T.log 2>&1 || { st "configs FAILED"; exit 1; }
[ -f $RUN/$T/rig/calibration.json ] || $PY -m sfagen calibrate $C/${T}_base.yaml --search --device cuda:0 > $RUN/logs/calibrate_$T.log 2>&1 || { st "calibrate FAILED"; exit 1; }
$PY -m sfagen table $C/${T}_base.yaml --device cuda:0 > $RUN/logs/table_$T.log 2>&1 || { st "table FAILED"; exit 1; }
GRPS=$(ls $C | sed -n "s/^${T}_\(.*\)\.yaml$/\1/p" | grep -v '^base$')
$PY $HERE/tools/source_positions.py $RUN/positions/$T.json $(for g in $GRPS; do echo $C/${T}_$g.yaml; done) > $RUN/logs/positions_$T.log 2>&1 || { st "positions FAILED"; exit 1; }
$PY $C/make_configs.py $RUN $RUN/positions $T >> $RUN/logs/configs_$T.log 2>&1
$PY $HERE/tools/r12_configs.py $T $R12 >> $RUN/logs/configs_$T.log 2>&1 || { st "r12 configs FAILED"; exit 1; }
ok=1
for g in $GRPS; do W=$R12/$T/$g
  [ -d $W ] || { mkdir -p $W; cp -r $RUN/$T/$g/cache $W/cache; cp $RUN/$T/$g/{calibration.json,table_height.json,lowest_arm.json} $W/; }
  ($PY -m sfagen generate $C/r12/${T}_$g.yaml --device cuda:0 > $L/generate_${T}_$g.log 2>&1 && $PY -m sfagen render $C/r12/${T}_$g.yaml --device cuda:0 > $L/render_${T}_$g.log 2>&1)
  r=$?; st "$g generate+render exit $r"; [ $r = 0 ] || ok=0
done
[ $ok = 1 ] && { CFG_ROOT=$C CFG_SUB=r12 TAG=r13 SRC_ROOT=$WT/artifacts/simbench_data/robotwin2_franka_pilot bash $HERE/tools/r11_package.sh $T $G $R12 $OUT && st "package done" || st "package FAILED"; }
