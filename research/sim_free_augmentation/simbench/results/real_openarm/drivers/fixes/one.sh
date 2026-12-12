#!/bin/bash
# one.sh VARIANT TASK : autoconfig only (CPU). A = main-pipeline code, B = branch OFF, C = branch ON
V=$1; t=$2; H=/home/stanley/Stanley_ws/lerobot_openarm_simbench; D=$H/artifacts/simbench_data; M=$H/artifacts/simbench_runs/real_openarm/merge_check
P="env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_VISIBLE_DEVICES= $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B -W ignore"
if [ "$V" = A ]; then SF=/tmp/claude-1000/s/657894673661/scratchpad/mainpipe/research/sim_free_augmentation/sfagen; else SF=$H/research/sim_free_augmentation/sfagen; fi
X=""; [ "$V" = C ] && X="--handover-ties"
case $t in
  pringles_v01|insertbattery_v03) DATA=$H/artifacts/simbench_runs/real_openarm/data_rigA/$t; A=$D/openarm_assets_3f7deda/openarm_csl_description; U=$A/openarm_bimanual_calibrated.urdf;;
  *) DATA=$D/robotwin_all50/$t; A=$D/rt_assets/embodiments/aloha-agilex/urdf; U=$A/arx5_sfagen.urdf;;
esac
O=$M/$V/setup_$t; rm -rf $O; mkdir -p $O
cd $SF && $P -m sfagen.autoconfig $DATA $U $O --package-dir $A --strict-inputs $X --task-name $t > $M/$V/$t.log 2>&1; echo "$V $t $?" >> $M/rc.txt
