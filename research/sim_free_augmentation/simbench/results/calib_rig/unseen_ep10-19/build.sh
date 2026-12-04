#!/bin/bash
H=/home/stanley/Stanley_ws/lerobot_openarm_simbench; R=$H/artifacts/simbench_runs; U=$R/calibgen_rig_unseen; D=$H/artifacts/simbench_data; A=$D/rt_assets/embodiments/aloha-agilex/urdf
P="env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=3 $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B"
cd $H/research/sim_free_augmentation/sfagen
for t in $(cut -f2 $U/pools.txt | head -5 | tr ' ' '\n' | sort); do
  [ -d $D/robotwin_unseen/$t ] || SUBSET_START=10 $P $H/research/sim_free_augmentation/simbench/tools/robotwin_subset.py $D/robotwin_unseen $t > $U/logs/subset_$t.log 2>&1 || { echo "$t subset FAIL"; continue; }
  [ -f $U/setup_$t/autoconfig.json ] || $P -m sfagen.autoconfig $D/robotwin_unseen/$t $A/arx5_sfagen.urdf $U/setup_$t --package-dir $A --camera $R/calibgen_all50/aloha_guess_camera.yaml --task-name aloha_$t > $U/logs/autoconfig_$t.log 2>&1 || echo "$t autoconfig FAIL"
done
echo BUILT
