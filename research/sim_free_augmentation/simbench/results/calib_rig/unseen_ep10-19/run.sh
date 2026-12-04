#!/bin/bash
# per-rig calibration driver (PROTOCOL.md): one rig_calib over all configs of the tasks in each pool
H=/home/stanley/Stanley_ws/lerobot_openarm_simbench; B=$H/artifacts/simbench_runs/calibgen_rig_unseen; G=$H/artifacts/simbench_runs/calibgen_rig_unseen
P="env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONUNBUFFERED=1 $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B"
TR=$H/research/sim_free_augmentation/simbench/results/r13/aloha_camera_truth.json
while IFS=$'\t' read -r pool tasks; do
  [ -n "$2" ] && [[ " $2 " != *" $pool "* ]] && continue
  [ -f $G/out_$pool/rig_calib.json ] && continue
  C=$(for t in $tasks; do ls $B/setup_$t/cfg_*.yaml; done)
  T0=$(date +%s)
  systemd-run --user --wait --pipe --quiet --collect --unit=rigu-$pool -p MemoryMax=40G -p MemorySwapMax=0 -p OOMPolicy=continue -p WorkingDirectory=$H/research/sim_free_augmentation/sfagen $P -m sfagen.rig_calib $G/out_$pool $C --workers 4 --gpus 0,1 --truth $TR > $G/logs/calib_$pool.log 2>&1 \
    && echo -e "$pool\tDONE\t$(( $(date +%s) - T0 ))" >> $G/status.tsv || echo -e "$pool\tCRASH\trig_calib" >> $G/status.tsv
done < $1
echo "ALLDONE" >> $G/status.tsv
