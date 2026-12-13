#!/bin/bash
# final strict task setup (final_strict/PROTOCOL.md R58): run_v14 with derived inputs only. bash run_final_task.sh TASK [...]; FIRSTEP=--first-episode for the rig-plane pre-pass
H=/home/stanley/Stanley_ws/lerobot_openarm_simbench; R=$H/artifacts/simbench_runs; F=$R/final_strict; S=/home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/rep1019/setup; W=${W:-5}; D=$H/artifacts/simbench_data
A=$D/rt_assets/embodiments/aloha-agilex/urdf
P="env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONUNBUFFERED=1 $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B"
cd /home/stanley/Stanley_ws/lerobot_openarm_v13rc/research/sim_free_augmentation/sfagen
for t in "$@"; do
  mkdir -p $S/logs; O=$S/setup_$t; L=$S/logs/$t; [ -f $O/times.json ] && continue; mkdir -p $O; pool=$(awk -v t=$t '{for(i=2;i<=NF;i++) if($i==t) print $1}' $F/pools.txt)
  st() { echo "$1 $2" >> $O/stages.txt; }
  t0=$(date +%s.%N)
  CUDA_VISIBLE_DEVICES= $P -m sfagen.autoconfig $D/robotwin_unseen/$t $A/arx5_sfagen.urdf $O --package-dir $A --strict-inputs --task-name $t > $L.autoconfig.log 2>&1; st autoconfig $?
  CUDA_VISIBLE_DEVICES= $P /home/stanley/Stanley_ws/lerobot_openarm_simbench/artifacts/simbench_runs/rep1019/adopt_rig.py $F $t $O $FIRSTEP >> $L.autoconfig.log 2>&1; st adopt_rig $?   # derived camera, calibration, wrist focal, rig plane
  CUDA_VISIBLE_DEVICES= $P $R/setup_all50/set_flag.py object_mask0 sam2_fallback $O/cfg*.yaml; st r18flag $?   # R18b on (as if default)
  CUDA_VISIBLE_DEVICES= $P $R/setup_all50/set_flag.py object_fit.support physical $O/cfg*.yaml; st r19flag $?   # R19 physical support
  CUDA_VISIBLE_DEVICES= $P $R/setup_all50/set_flag.py object_track_seed mask0_if_missed $O/cfg*.yaml; st r21flag $?   # R21 seed only when the default prompt misses the contact-holding frame-0 mask
  CUDA_VISIBLE_DEVICES= $P $R/setup_all50/set_flag.py lag_search hill $O/cfg*.yaml; st s4hflag $?   # S4h hill-climb lag
  CUDA_VISIBLE_DEVICES= $P $R/setup_all50/set_flag.py object_fit.procs ${PROCS:-8} $O/cfg*.yaml; st procs$PROCS $?   # fit processes 4 -> 8 (identical results)
  if [ -n "$WARM" ]; then CUDA_VISIBLE_DEVICES= $P $R/setup_all50/set_flag.py object_fit.warm_only true $O/cfg*.yaml; st warmonly $?; fi   # S4w (approximate): cold multistart only in the first fit per object
  if [ -n "$LAGPAIRS" ]; then CUDA_VISIBLE_DEVICES= $P $R/setup_all50/set_flag.py lag_pairs $LAGPAIRS $O/cfg*.yaml; st lagpairs $?; fi   # S4p (approximate): photometric lag on LAGPAIRS motion pairs
  if [ -n "$WFB" ]; then CUDA_VISIBLE_DEVICES= $P $R/setup_all50/set_flag.py object_fit.warm_fallback_rel $WFB $O/cfg*.yaml; st warmfallback $?; fi   # S4w2: cold refit when a warm fit changes a dim by > WFB
  if [ -z "$NOXDEMO" ]; then n=$(CUDA_VISIBLE_DEVICES= $P -c "import sys,glob;from sfagen.context import Context;print(sum(len(Context(c).episodes()) for c in glob.glob('$O/cfg_*.yaml')))"); \
    CUDA_VISIBLE_DEVICES= $P $R/setup_all50/set_flag.py xdemo_board $O/xdemo_board $O/cfg*.yaml && CUDA_VISIBLE_DEVICES= $P $R/setup_all50/set_flag.py xdemo_expected $n $O/cfg*.yaml; st "r37 xdemo $n" $?; fi   # R37 cross-demo frame-0 choice
  if [ -z "$NOR39" ]; then CUDA_VISIBLE_DEVICES= $P $R/setup_all50/set_flag.py sam3_board $O/sam3_board $O/cfg*.yaml; st "r39 flag" $?; fi   # R39 SAM 3 completion of frame-0 masks
  if [ -z "$NOR40" ]; then CUDA_VISIBLE_DEVICES= $P $R/setup_all50/set_flag.py object_fit.enclose_beta0 2.0 $O/cfg*.yaml; st "r40 flag" $?; fi   # R40 Tversky enclosure, frame 0
  if [ -z "$NOR39" ]; then CUDA_VISIBLE_DEVICES= $P $R/setup_all50/set_flag.py sam3_fill_holes true $O/cfg*.yaml; st "r39b flag" $?; fi   # R39b hole-filled SAM 3 instances
  if [ -z "$NOR41" ]; then CUDA_VISIBLE_DEVICES= $P $R/setup_all50/set_flag.py object_fit.contact_enclose true $O/cfg*.yaml; st "r41 flag" $?; fi   # R41 contact enclosure
  if [ -z "$NOR39" ] && [ -z "$NOR46" ]; then CUDA_VISIBLE_DEVICES= $P $R/setup_all50/set_flag.py static_consensus true $O/cfg*.yaml; st "r46 flag" $?; fi   # R46 static-period consensus of the frame-0 mask (needs the R39 board)
  if [ -z "$NOR47" ]; then CUDA_VISIBLE_DEVICES= $P $R/setup_all50/set_flag.py object_fit.push_detect true $O/cfg*.yaml; st "r47 flag" $?; fi   # R47 pre-grasp push: two table poses
  if [ -z "$NOR56" ]; then CUDA_VISIBLE_DEVICES= $P $R/setup_all50/set_flag.py object_fit.contact_offimage true $O/cfg*.yaml; st "r56 flag" $?; fi   # R56 off-image contacts of border-cut objects
  if [ -z "$NOR57" ]; then CUDA_VISIBLE_DEVICES= $P $R/setup_all50/set_flag.py sam3_prompts '[object, item]' $O/cfg*.yaml; st "r57 flag" $?; CUDA_VISIBLE_DEVICES= $P $R/setup_all50/set_flag.py sam3_edge_if_cut true $O/cfg*.yaml; st "r57b flag" $?; fi   # R57 SAM 3 board prompts
  t1=$(date +%s.%N); CF=$(ls $O/cfg_*.yaml); mkdir -p $O/fast
  for c in $CF; do grep -q "type: cylinder" $c && { $P -m sfagen table $c --device cuda:0 >> $L.table.log 2>&1; st "table $(basename $c)" $?; }; done
  t2=$(date +%s.%N)
  ( for c in $CF; do CUDA_VISIBLE_DEVICES= nice -n 10 $P -m sfagen preflight $c >> $L.preflight.log 2>&1; st "preflight $(basename $c)" $?; done; date +%s.%N > $O/preflight_end ) &   # CPU only: runs alongside the reconstruction
  if [ -z "$NOR39" ]; then ( CUDA_VISIBLE_DEVICES=1 nice -n 5 $P -m sfagen.sam3_board $O/sam3_board cuda:0 $CF > $L.sam3.log 2>&1; st sam3board $? ) & fi   # R39: runs alongside the reconstruction
  t3=$(date +%s.%N)
  $P -m sfagen.fast $O/fast $O/cfg.yaml N=1 $CF --workers $W --gpus 0,1 --stages recon > $L.recon.log 2>&1; st recon $?; wait
  t4=$(date +%s.%N)
  python3 -c "import json;print(json.dumps({'task':'$t','pool':'$pool','autoconfig_s':$t1-$t0,'table_s':$t2-$t1,'preflight_s':$(cat $O/preflight_end)-$t2,'recon_s':$t4-$t3,'preflight_recon_wall_s':$t4-$t2,'workers':$W}))" > $O/times.json
done
echo DONE_setup "$@" >> $S/status.txt
