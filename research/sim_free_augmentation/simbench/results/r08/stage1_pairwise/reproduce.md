# Reproduce the pair-specific Stage 1 run

Use simbench `main-pipeline` at base `14be040` with these local Stage 1 sources. The config preserves the original RGB reconstruction model and adds collision-only geometry. Copy the matching R04 reconstruction cache to a fresh directory. Keep the original run and failed uniform-margin experiments as evidence.

```bash
cd ~/Stanley_ws/lerobot_openarm_simbench
sb="$PWD/research/sim_free_augmentation/simbench"
sf="$PWD/research/sim_free_augmentation/sfagen"
cfg="$sb/configs/r08/openarm_pairwise.yaml"
original="$PWD/artifacts/simbench_runs/r08_stage1_openarm/all"
out=$(mktemp -d "$PWD/artifacts/simbench_runs/r08_pairwise_replay.XXXXXX")
mkdir "$out/all"
cp -a "$original/cache" "$out/all/"
cp "$original"/{calibration.json,table_height.json,lowest_arm.json} "$out/all/"
py=(env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$HOME/Stanley_ws/lerobot_openarm/.venv/bin/python" -B)
(
  cd "$sf"
  "${py[@]}" -m sfagen generate "$cfg" --work-dir "$out/all"
  "${py[@]}" -m sfagen render "$cfg" --work-dir "$out/all"
)
"${py[@]}" "$sb/tools/balanced_select.py" "$out" "$cfg" N=100
"$sb/tools/guard_openarm.sh" "r08_pairwise_replay_$(date +%s)"
```

The first recorded execution is `artifacts/simbench_runs/r08_stage1_pairwise/`. Its `all/candidates/ep*/checks.json` records the failing pair for every proposal. The complete input, code and evidence hashes are in `metrics.json`. The guard output is `artifacts/simbench_runs/guard_r08_stage1_pairwise_flags_off/guard_result.json`.
