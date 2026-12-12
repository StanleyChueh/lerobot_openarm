#!/bin/bash
# E2E-50 per-task generation (PROTOCOL.md). bash e2e_task.sh TASK [...]; setups copied from final_strict/run
H=/home/stanley/Stanley_ws/lerobot_openarm_simbench; R=$H/artifacts/simbench_runs; E=$R/real_openarm/f1/gen; SRC=${SRC:-$R/real_openarm/run_f1}; W=${W:-6}; N=${N:-10}
P="env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1 $HOME/Stanley_ws/lerobot_openarm/.venv/bin/python -B"
cd $H/research/sim_free_augmentation/sfagen
for t in "$@"; do
  O=$E/run/$t; L=$E/logs/$t; mkdir -p $E/logs; [ -f $O/e2e_times.json ] && continue
  if [ ! -d $O ]; then cp -r $SRC/setup_$t $O && sed -i "s#$SRC/setup_$t#$O#g" $O/cfg*.yaml || { echo "$t copy fail" >> $E/status.txt; continue; }; fi
  CUDA_VISIBLE_DEVICES= $P - $O/cfg*.yaml <<'PY'
import sys, yaml
for f in sys.argv[1:]:
    c = yaml.safe_load(open(f))
    c.setdefault("render", {}).update(membrane_fill=True, arm_hole_inpaint="fill_keep")   # R50 + R55e
    c.setdefault("plan", {}).update(persist_to_end=True, co_grasp=True)                    # R51 + R52
    c["variations"]["object_targets"]["max_shift_m"] = 0.11                              # Amendment 1: R1 r*
    c["variations"]["object_targets"]["grid_step_m"] = 0.015   # gen100: denser lattice (3 cm: 383 candidates, ~31 expected passes)
    c["source"]["episodes"] = [0, 8]                                                  # F1 C3: only the two demos that had the duplicate can
    c["render"].update(rig_background=str(__import__("pathlib").Path(f).parent / "rigbg.npy"), effect_mask={"radius": 25, "tau": 12}, robot_atlas_pool=True, rig_geo=True, object_trim=True, object_erode=3, object_texture=True, quality_gate=__import__("json").loads(__import__("os").environ["QG"]))   # R59 + R63 + R64b + R65 (+ R65c gate)
    open(f, "w").write(yaml.safe_dump(c, sort_keys=False))
PY
  t0=$(date +%s.%N)
  $P -m sfagen.fast $O $O/cfg.yaml N=$N $(ls $O/cfg_*.yaml) --workers $W --gpus 0,1 --stages ${STAGES:-plan,render,build} > $L.gen.log 2>&1; rc=$?
  if [ $rc -ne 0 ]; then W2=4; echo "$t retry W=4 $(date +%H:%M)" >> $E/status.txt   # Amendment 4b: one automatic retry at W=4, time counted
    $P -m sfagen.fast $O $O/cfg.yaml N=$N $(ls $O/cfg_*.yaml) --workers 4 --gpus 0,1 --stages ${STAGES:-plan,render,build} > $L.gen2.log 2>&1; rc=$?; else W2=$W; fi
  t1=$(date +%s.%N); echo "$t gen $rc $(date +%H:%M)" >> $E/status.txt
  python3 -c "import json;print(json.dumps({'task':'$t','rc':$rc,'gen_wall_s':$t1-$t0,'N':$N,'workers':$W2}))" > $O/e2e_times.json
  [ $rc -eq 0 ] && CUDA_VISIBLE_DEVICES= $P $R/real_openarm/gen/e2e_ghost.py $O >> $E/status.txt 2> $L.ghost.log   # Amendment 3 automatic ghost check
done
