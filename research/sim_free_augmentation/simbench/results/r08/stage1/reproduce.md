# Stage 1 local reproduction

From the simbench worktree at 14be040 with the accompanying uncommitted Stage 1 files, use the pinned source revision in stage1_metrics.json and the worktree's existing R04 and R06/F inputs. Choose a fresh artifact directory for each replay. Only read the original checkout's virtual environment and model.

```bash
cd ~/Stanley_ws/lerobot_openarm_simbench
sf=research/sim_free_augmentation/sfagen
sb=research/sim_free_augmentation/simbench
res=$sb/results/r08/stage1
cfg=$sb/configs/r08/openarm_stage1.yaml
new_run=$(mktemp -d "$PWD/artifacts/simbench_runs/r08_replay.XXXXXX")
mkdir "$new_run/all"
cp artifacts/simbench_runs/r04_openarm/all/{calibration.json,table_height.json,lowest_arm.json} "$new_run/all/"
py=(env -u PYTHONPATH -u LD_LIBRARY_PATH HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 "$HOME/Stanley_ws/lerobot_openarm/.venv/bin/python" -B)
"${py[@]}" "$sb/tools/model_check.py" "$cfg" "$new_run/model_before" --work-dir "$new_run/all" --lags "$res/lags.json"
"${py[@]}" "$sb/tools/model_check.py" "$res/offset_candidate.yaml" "$new_run/model_candidate" --work-dir "$new_run/all" --lags "$res/lags.json"
"${py[@]}" "$sb/tools/clearance_bound.py" "$cfg" "$new_run/all"
(cd "$sf" && "${py[@]}" -m sfagen generate "$OLDPWD/$cfg" --work-dir "$new_run/all")
"${py[@]}" "$sb/tools/balanced_select.py" "$new_run" "$cfg" N=100
"$sb/tools/guard_openarm.sh" "r08_replay_$(date +%s)"
```

The R04 worktree model, body camera and table calibration were retained. The ten reconstruction caches were rebuilt. The frozen upper bound rejects every variation before IK; balanced_select receives the complete set of passing, rendered variations (empty). The guard separately rendered its four passing baseline trajectories. The calibration setup script and protocol in offset/ document the fixed R06/F observations and held-out split. Recreate offset/setup.py in a fresh offset/ directory first, then run sfagen calibrate with the generated config from the sfagen package directory. The fresh episode 1 observation used by the fit is preserved in artifacts/simbench_runs/r08_stage1_openarm/fit_observations/. The complete paired mount replay is in artifacts/simbench_runs/r08_stage1_openarm/mount_evidence.tar.gz (SHA256 a07165427e30092dacb6397e344ef0a521171e849dcac01717d60f205247db0c). Stored source arrays in source_identity.json are represented by SHA256 over contiguous float32 state and action bytes.

Recreate the figures by copying the stage1 evidence to a fresh plotting directory and running figures.py WORKTREE PLOTTING_DIRECTORY. It reads the existing Stage 1 config and pinned v04 mixed data. Numerical clearance is computed from state at the recorded frame. Model-check outlines use visible URDF mesh samples on the nearest video frame according to the frozen per-demo lag. Fractional-frame lag, segmentation uncertainty and single-camera depth ambiguity remain.

## Verification after independent review

The initial run is under `artifacts/simbench_runs/r08_stage1_openarm`. Its three changed Python sources and the initial clearance tests are preserved under `as_run/`, and the original source hashes remain in the top-level fields of `stage1_metrics.json`. The final replay is under `r08_stage1_openarm_final/`. It copied the ten byte-identical reconstruction caches into a fresh work directory, reran generation and the N=100 selector, and retained the complete checks and manifests. Run the same two commands above with the final sources and the same caches to repeat it. The final guard is under `guard_r08_stage1_final_flags_off/`. The `final_verification` field records the final run and code hashes. The review file describes the initially audited implementation.
