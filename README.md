# LeRobot OpenArm: collect, train and evaluate VLA policies on the real robot

This is the **robot execution branch** (the default branch). Everything below the branch map covers how to set up,
teleoperate, record, train and evaluate on OpenArm.

The simulation-free data augmentation pipeline (sfagen) lives on **`main-pipeline`**. Its README lists the published
datasets, results and the exact commands to reproduce them. All older research branches are archived under `archive/*`
(every commit is kept).

## Branch map

```mermaid
flowchart LR
    BASE["official-lerobot-quest (default)<br/>RUN THE ROBOT<br/>teleop · record · train · evaluate"]
    MAIN["main-pipeline<br/>sfagen pipeline v1 + v04 even spread<br/>OpenArm v04 + RoboTwin 2.0 datasets"]
    DOCS["docs/sfagen-visual-walkthrough<br/>visual guide of the method"]
    ARCH["archive/*<br/>earlier research branches (frozen)"]
    BASE -->|"real demos (recording)"| MAIN
    ARCH -->|"history: v00 → v03"| MAIN
    MAIN --> DOCS
    classDef run fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef active fill:#dcfce7,stroke:#16a34a,color:#14532d
    classDef frozen fill:#f3f4f6,stroke:#6b7280,color:#374151
    class BASE run
    class MAIN,DOCS active
    class ARCH frozen
```

| Branch | What it is for | Status | Key commit / data |
|---|---|---|---|
| [`official-lerobot-quest`](https://github.com/StanleyChueh/lerobot_openarm/tree/official-lerobot-quest) **(default)** | Robot execution: Quest teleop, recording, training, real/sim evaluation | active | this README |
| [`main-pipeline`](https://github.com/StanleyChueh/lerobot_openarm/tree/main-pipeline) | **sfagen main pipeline**: simulation-free augmentation for OpenArm and RoboTwin 2.0 (pipeline v1, targets from the source demos, exactly 100 evenly spread synthetic episodes per dataset) | active | `ethanCSL/openarm_pringles_lerobot_{real_to_sim,real_and_sim}_10_3cam_v04`; `ethanCSL/robotwin_*_lerobot_*_10` |
| [`docs/sfagen-visual-walkthrough`](https://github.com/StanleyChueh/lerobot_openarm/tree/docs/sfagen-visual-walkthrough) | Stage-by-stage visual guide of the sfagen method | showcase | `research/sim_free_augmentation/sfagen_visual_guide/index.html` |
| `research/residual-rl` | Residual RL on the frozen battery GR00T: a small correction of the right hand during the insertion, learned on the real robot | built and rehearsed without the robot, no robot run yet | `research/residual_rl/README.md` |

**Archived 2026-11-16** (branch moved to `archive/<old name>`, commit unchanged; sealed protocols and notes that cite
the old names resolve through the archive branch):

| Archive branch | Was | Key commit |
|---|---|---|
| [`archive/main`](https://github.com/StanleyChueh/lerobot_openarm/tree/archive/main) | mirror of the default branch | `5e203ea` |
| [`archive/research/sfagen-v02`](https://github.com/StanleyChueh/lerobot_openarm/tree/archive/research/sfagen-v02) | sfagen v02 → v03 rev 2 (published v03 datasets); contained in `main-pipeline` | `49957aa` |
| [`archive/research/sfagen-wrist-render`](https://github.com/StanleyChueh/lerobot_openarm/tree/archive/research/sfagen-wrist-render) | sfagen v01: rendered wrists, 1/2/4/10-demo datasets; contained in `main-pipeline` | `77e52d4` |
| [`archive/research/sfagen-few-source`](https://github.com/StanleyChueh/lerobot_openarm/tree/archive/research/sfagen-few-source) | shift limit and fewest-demos study; contained in `main-pipeline` | `b8a60e9` |
| [`archive/research/sfagen-workspace-f1w`](https://github.com/StanleyChueh/lerobot_openarm/tree/archive/research/sfagen-workspace-f1w) | F1W planner, source-budget datasets | `eaabf55` |
| [`archive/research/sfagen-unified-pipeline`](https://github.com/StanleyChueh/lerobot_openarm/tree/archive/research/sfagen-unified-pipeline) | first published generator (4 HF datasets) | `f27358c` |
| [`archive/research/contact-aware-augmentation`](https://github.com/StanleyChueh/lerobot_openarm/tree/archive/research/contact-aware-augmentation) | earlier sim-free studies (Gate 0/1/1R, v1–v4B.1, SD10), frozen | `6ac0f79` |
| [`archive/research/sd10-g1-generation`](https://github.com/StanleyChueh/lerobot_openarm/tree/archive/research/sd10-g1-generation) | SD10-G1 screen, INCONCLUSIVE, frozen | `6474bee` |
| [`archive/force-aware/gate2a-bench-prep`](https://github.com/StanleyChueh/lerobot_openarm/tree/archive/force-aware/gate2a-bench-prep) | motor telemetry + Gate-2A bench readiness | `6868dd6` |
| [`archive/research/factr2-next-openarm`](https://github.com/StanleyChueh/lerobot_openarm/tree/archive/research/factr2-next-openarm) | FACTR2/NEXT effort estimation (offline) | `0eeef77` |
| [`archive/official-lerobot-quest-real2sim2real-v0-codex`](https://github.com/StanleyChueh/lerobot_openarm/tree/archive/official-lerobot-quest-real2sim2real-v0-codex) | legacy real→sim replay (physics simulator), frozen | `14c2376` |

**Superseded tags:** `archive/docs-sfagen-visual-walkthrough-2026-11-12`, `archive/force-aware/telemetry-gate1-2026-11-05`.

**New work:** sfagen work starts from `main-pipeline`; robot-side work goes on this branch. Rules for syncing branches
are in [docs/BRANCH_WORKFLOW.md](docs/BRANCH_WORKFLOW.md).

![Real and sim data collection, training and evaluation pipeline](docs/pipeline.svg)

Collect data on the real robot (Steps 0-5) or in Isaac Sim ([Sim Steps 1-6](#isaac-sim---robottypeopenarm_isaac)),
train, then evaluate on the real arm or in sim.

```
Quest app (UDP :5006) -> openarm_quest teleop (mink IK) -> lerobot-record (30 Hz) -> openarm_umeow robot -> CAN
```

> ⚠️ Do **not** use the official `--robot.type=openarm_follower` / `lerobot-calibrate` on this robot: its
> calibration writes a new zero into the motors and breaks `calibration.json`.

### Step 0. One-time setup

```bash
cd ~/Stanley_ws/lerobot_openarm
git checkout official-lerobot-quest
uv sync                      # installs lerobot, both plugins and the IK libraries
```

### Step 1. CAN-FD links up (once per boot)

```bash
cd ~/Stanley_ws/openarm_can/setup && sudo ./my_arm
```

### Step 2. Teleoperate the real arm (no recording)

```bash
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
lerobot-teleoperate \
  --robot.type=openarm_umeow \
  --robot.right_port=can0 --robot.left_port=can1 \
  --teleop.type=openarm_quest \
  --fps=30
```

Type `YES` (the arms go home), press **X** in the headset to start, **Ctrl-C** to stop.

### Step 3. Record a dataset

```bash
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
lerobot-record \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}" \
  --teleop.type=openarm_quest \
  --dataset.repo_id=ethanCSL/openarm_pringles_lerobot_real_v00 --dataset.no_stamp=true \
  --dataset.single_task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.num_episodes=50 --dataset.fps=30 \
  --dataset.episode_time_s=120 --dataset.reset_time_s=15 \
  --dataset.streaming_encoding=true --dataset.encoder_threads=2 \
  --display_data=true  --teleop.smoothing_beta=1.0 --teleop.smoothing_delay_s=0.1
```

Run the same command again to continue the local dataset (only a local copy is continued, never the Hub's). `--dataset.num_episodes` is the total to reach: with 21 episodes recorded, `--dataset.num_episodes=40` records 19 more. `--dataset.push_to_hub=false` keeps it local.

### Quest controls

| Quest | state | what happens |
|---|---|---|
| **1st X** | `HELD` | start recording (`LIVE`) |
| **2nd X** | `LIVE` | return home slowly, then save the episode |
| **Y** | `LIVE` / `PAUSED` / `HELD` (episode open) | discard the episode and return home |
| **A** | `LIVE` | precision mode: hand motion scaled ×0.25 (`--teleop.precision_scale`), tremor filtered harder (`--teleop.precision_min_cutoff`) |
| **2nd A** | `LIVE` (precision) | screw lock: only twist about / push along each gripper's axis (still ×0.25) |
| **B** | `LIVE` | back to normal 1:1 motion (each `X` start is also normal) |
| **Grip** (hold) | `LIVE` | clutch: that arm holds while the hand moves; release to follow on from there (ratchet a screw) |
| **Triggers** | `LIVE` | close the grippers |

Check the recorded data:

```bash
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
lerobot-dataset-viz --repo-id ethanCSL/openarm_pringles_lerobot_real_v00 --episode-index 0
```

### Step 3.5 Replay episode

```bash
lerobot-replay   --robot.type=openarm_umeow   --robot.right_port=can0   --robot.left_port=can1   --dataset.repo_id=ethanCSL/openarm_pringles_lerobot_real_10_v00   --dataset.episode=8
```

### Step 4. Train

Training runs on the training machine with the lerobot fork
[`StanleyChueh/lerobot`](https://github.com/StanleyChueh/lerobot), branch `update_dev` (commit `1e5f2049e`)
or `update_dev_v2`; this machine runs collection and evaluation with official lerobot `3f2c29ef` (`.venv`).
The training branch decides the evaluation venv: see [Step 5](#which-venv).
On a 16 GB GPU, SmolVLA needs `--batch_size=32 --steps=40000` (batch 64 runs out of memory).
`--dataset.image_transforms.enable=true` turns on image augmentation.

**SmolVLA**:

```bash
cd ~/Stanley_ws/lerobot_experiment/lerobot && conda activate lerobot
lerobot-train   --policy.path=lerobot/smolvla_base   --dataset.repo_id=ethanCSL/openarm_pringles_lerobot_real_v00   --rename_map='{"observation.images.right_wrist_cam": "observation.images.camera1", "observation.images.wrist_cam": "observation.images.camera2", "observation.images.body_cam": "observation.images.camera3"}'   --policy.repo_id=ethanCSL/openarm_pringles_lerobot_real_smolvla_v00   --batch_size=16 --steps=20000 --policy.device=cuda   --output_dir=outputs/train/openarm_pringles_lerobot_real_smolvla_v00   --job_name=openarm_pringles_lerobot_real_smolvla_v00   --wandb.enable=false --dataset.image_transforms.enable=true --dataset.image_transforms.random_order=true --dataset.image_transforms.max_num_transforms=6
```

**GR00T N1.7** (does not fit a 16 GB GPU):

```bash
lerobot-train --policy.type=groot --policy.base_model_path=nvidia/GR00T-N1.7-3B \
  --policy.chunk_size=16 --policy.n_action_steps=16 \
  --policy.use_relative_actions=true --policy.relative_exclude_joints='["LJ8", "RJ8"]' \
  --dataset.repo_id=ethanCSL/openarm_pringles_lerobot_real_v00 \
  --policy.repo_id=ethanCSL/openarm_pringles_lerobot_real_gr00t_v00 \
  --batch_size=64 --steps=20000 --policy.device=cuda \
  --output_dir=outputs/train/openarm_pringles_lerobot_real_gr00t_v00 --job_name=openarm_pringles_lerobot_real_gr00t_v00 \
  --wandb.enable=true --dataset.image_transforms.enable=true --dataset.image_transforms.random_order=true --dataset.image_transforms.max_num_transforms=6
```

**pi0.5**:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True lerobot-train \
  --policy.path=lerobot/pi05_base \
  --dataset.repo_id=ethanCSL/openarm_pringles_lerobot_real_v00 \
  --rename_map='{"observation.images.body_cam": "observation.images.base_0_rgb", "observation.images.wrist_cam": "observation.images.left_wrist_0_rgb", "observation.images.right_wrist_cam": "observation.images.right_wrist_0_rgb"}' \
  --policy.dtype=bfloat16 --policy.gradient_checkpointing=true \
  --policy.repo_id=ethanCSL/openarm_pringles_lerobot_real_pi05_v00 \
  --batch_size=32 --steps=30000 --policy.device=cuda \
  --output_dir=outputs/train/openarm_pringles_lerobot_real_pi05_v00 --job_name=openarm_pringles_lerobot_real_pi05_v00 \
  --wandb.enable=true --dataset.image_transforms.enable=true --dataset.image_transforms.random_order=true --dataset.image_transforms.max_num_transforms=6
```

#### Training-time RTC (smoother async + RTC)

Training-time RTC ([Black et al. 2025, arXiv 2512.05964](https://arxiv.org/abs/2512.05964)) teaches the policy to
continue the actions already committed while it was thinking. At inference those actions are fixed in place, with
no guidance step, so there is no extra compute. It needs the `update_dev` fork at commit `30ba4d46` or later (GR00T and SmolVLA;
pi0.5 already had it). The commands below are the ones above with one flag added and a new `*_ttrtc_*` name:

`--policy.rtc_training_max_delay=<d>`: the longest delay, in control steps, the model learns to continue from.
Pick `d = ceil(worst inference latency in s × 30 fps) + 2`. It must stay below `chunk_size` and must not exceed the
`execution_horizon` you evaluate with. Starting points: GR00T `6` (chunk 16, horizon 8), SmolVLA `8` (horizon 10),
pi0.5 `10` (horizon 20). Fine-tuning from an existing checkpoint (`--policy.path=<your model>`) for a few thousand
steps also works, but give the run a new `repo_id`.

**SmolVLA** (`d=8`):

```bash
lerobot-train   --policy.path=lerobot/smolvla_base   --policy.rtc_training_max_delay=8   --dataset.repo_id=ethanCSL/openarm_pringles_lerobot_real_v00   --rename_map='{"observation.images.right_wrist_cam": "observation.images.camera1", "observation.images.wrist_cam": "observation.images.camera2", "observation.images.body_cam": "observation.images.camera3"}'   --policy.repo_id=ethanCSL/openarm_pringles_lerobot_real_smolvla_ttrtc_v00   --batch_size=16 --steps=20000 --policy.device=cuda   --output_dir=outputs/train/openarm_pringles_lerobot_real_smolvla_ttrtc_v00   --job_name=openarm_pringles_lerobot_real_smolvla_ttrtc_v00   --wandb.enable=false --dataset.image_transforms.enable=true --dataset.image_transforms.random_order=true --dataset.image_transforms.max_num_transforms=6
```

**GR00T N1.7** (`d=6`):

```bash
lerobot-train --policy.type=groot --policy.base_model_path=nvidia/GR00T-N1.7-3B \
  --policy.chunk_size=16 --policy.n_action_steps=16 \
  --policy.use_relative_actions=true --policy.relative_exclude_joints='["LJ8", "RJ8"]' \
  --policy.rtc_training_max_delay=6 \
  --dataset.repo_id=ethanCSL/openarm_pringles_lerobot_real_v00 \
  --policy.repo_id=ethanCSL/openarm_pringles_lerobot_real_gr00t_ttrtc_v00 \
  --batch_size=64 --steps=20000 --policy.device=cuda \
  --output_dir=outputs/train/openarm_pringles_lerobot_real_gr00t_ttrtc_v00 --job_name=openarm_pringles_lerobot_real_gr00t_ttrtc_v00 \
  --wandb.enable=true --dataset.image_transforms.enable=true --dataset.image_transforms.random_order=true --dataset.image_transforms.max_num_transforms=6
```

**pi0.5** (`d=10`):

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True lerobot-train \
  --policy.path=lerobot/pi05_base --policy.rtc_training_max_delay=10 \
  --dataset.repo_id=ethanCSL/openarm_pringles_lerobot_real_v00 \
  --rename_map='{"observation.images.body_cam": "observation.images.base_0_rgb", "observation.images.wrist_cam": "observation.images.left_wrist_0_rgb", "observation.images.right_wrist_cam": "observation.images.right_wrist_0_rgb"}' \
  --policy.dtype=bfloat16 --policy.gradient_checkpointing=true \
  --policy.repo_id=ethanCSL/openarm_pringles_lerobot_real_pi05_ttrtc_v00 \
  --batch_size=32 --steps=30000 --policy.device=cuda \
  --output_dir=outputs/train/openarm_pringles_lerobot_real_pi05_ttrtc_v00 --job_name=openarm_pringles_lerobot_real_pi05_ttrtc_v00 \
  --wandb.enable=true --dataset.image_transforms.enable=true --dataset.image_transforms.random_order=true --dataset.image_transforms.max_num_transforms=6
```

Evaluate these models with RTC mode `trained`: see [Training-time RTC models](#ttrtc-eval) in Step 5.
GR00T with relative actions needs `update_dev` at `30ba4d46` or later for RTC at all. Before that fix, GR00T with
`use_relative_actions=true` silently dropped the RTC prefix, so earlier GR00T "RTC" and "async + RTC" runs ran
without guidance.

### Step 5. Evaluate on the real robot: normal, RTC, async, async + RTC

| mode | tool |
|---|---|
| normal | `lerobot-rollout` |
| RTC | `lerobot-rollout --inference.type=rtc` |
| async | `policy_server` + `robot_client` |
| async + RTC | `policy_server --rtc=true` + `robot_client` |

Models: SmolVLA `ethanCSL/openarm_pringles_lerobot_real_smolvla_v00`, GR00T N1.7
`ethanCSL/openarm_pringles_lerobot_real_gr00t_v00`, pi0.5 `ethanCSL/openarm_pringles_lerobot_real_pi05_v00`.

During an episode: **Enter** ends it, **Left arrow** reruns it, **Esc** stops. `--display_data=false` turns
off the rerun window.

Every evaluation command below (real arm and Isaac) records the episodes as a LeRobot dataset and pushes it to the
Hugging Face Hub (log in once with `hf auth login`):

| mode | dataset flag | name | pushed |
|---|---|---|---|
| normal, RTC (`lerobot-rollout`, native) | `--dataset.repo_id=<user>/rollout_<name> --dataset.push_to_hub=true` | must start with `rollout_` (lerobot's rule); a date-time suffix is added, so every run is a new dataset | when the run ends, also after Esc |
| async, async + RTC (`robot_client`, ours) | `--record_repo_id=<user>/eval_<name>` | must start with `eval_`; a rerun replaces it (`--resume=true` adds to it) | only once all `--num_episodes` episodes have run; stopped early, it stays local |

Details of `--record_repo_id`: [Recording the evaluation](#recording-the-evaluation).

<a id="which-venv"></a>
#### Which venv: the lerobot branch the model was trained on

All four modes use the same commands for both. Only the `source` line differs:

| trained on | `source` line |
|---|---|
| `update_dev` | `source .venv/bin/activate` |
| `update_dev_v2` | `source .venv-v2/bin/activate` |
| `update_dev` >= `30ba4d46` with `--policy.rtc_training_max_delay` | `source .venv-v2/bin/activate` (fork on `update_dev`) |

`.venv-v2` has the fork installed editable from `~/Stanley_ws/lerobot`, plus both plugins: it runs whichever branch
is checked out there (`git -C ~/Stanley_ws/lerobot branch --show-current`). Training-time RTC models need
`update_dev` checked out. Official `3f2c29ef` in `.venv` cannot load SmolVLA or GR00T configs that carry
`rtc_training_max_delay`. Never run `uv sync` / `uv run` in it. Run the policy server and the robot client in the same venv.

#### Normal

`--dataset.repo_id` must start with `rollout_`; `--dataset.push_to_hub=true` pushes it when the run ends.

```bash
# SmolVLA
lerobot-rollout --strategy.type=episodic \
  --policy.path=ethanCSL/openarm_pringles_lerobot_real_smolvla_v00 \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}" \
  --rename_map='{"observation.images.right_wrist_cam": "observation.images.camera1", "observation.images.wrist_cam": "observation.images.camera2", "observation.images.body_cam": "observation.images.camera3"}' \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.repo_id=ethanCSL/rollout_openarm_pringles_lerobot_real_smolvla_v00 --dataset.push_to_hub=true \
  --dataset.single_task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.num_episodes=100 --dataset.episode_time_s=15 --dataset.reset_time_s=5 \
  --display_data=true

# GR00T N1.7
lerobot-rollout --strategy.type=episodic \
  --policy.path=ethanCSL/openarm_pringles_lerobot_real_gr00t_v00 \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}" \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.repo_id=ethanCSL/rollout_openarm_pringles_lerobot_real_gr00t_v00 --dataset.push_to_hub=true \
  --dataset.single_task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.num_episodes=100 --dataset.episode_time_s=15 --dataset.reset_time_s=5 \
  --display_data=true

# pi0.5
lerobot-rollout --strategy.type=episodic \
  --policy.path=ethanCSL/openarm_pringles_lerobot_real_pi05_v00 \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}" \
  --rename_map='{"observation.images.body_cam": "observation.images.base_0_rgb", "observation.images.wrist_cam": "observation.images.left_wrist_0_rgb", "observation.images.right_wrist_cam": "observation.images.right_wrist_0_rgb"}' \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.repo_id=ethanCSL/rollout_openarm_pringles_lerobot_real_pi05_v00 --dataset.push_to_hub=true \
  --dataset.single_task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.num_episodes=100 --dataset.episode_time_s=15 --dataset.reset_time_s=5 \
  --display_data=true
```

#### RTC

pi0.5 on the real arm: use async + RTC instead (here it gets no actions through).

```bash
# SmolVLA
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
lerobot-rollout --strategy.type=episodic \
  --inference.type=rtc --inference.rtc.mode=guided \
  --inference.rtc.execution_horizon=10 --inference.rtc.max_guidance_weight=10.0 \
  --policy.path=ethanCSL/openarm_pringles_lerobot_real_smolvla_v00 \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}" \
  --rename_map='{"observation.images.right_wrist_cam": "observation.images.camera1", "observation.images.wrist_cam": "observation.images.camera2", "observation.images.body_cam": "observation.images.camera3"}' \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.repo_id=ethanCSL/rollout_smolvla_rtc_pringles_v00 --dataset.push_to_hub=true \
  --dataset.single_task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.num_episodes=10 --dataset.episode_time_s=60 --dataset.reset_time_s=60 \
  --display_data=true

# GR00T N1.7
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
lerobot-rollout --strategy.type=episodic \
  --inference.type=rtc --inference.rtc.mode=guided \
  --inference.rtc.execution_horizon=8 --inference.rtc.max_guidance_weight=10.0 \
  --inference.queue_threshold=8 \
  --policy.path=ethanCSL/openarm_pringles_lerobot_real_gr00t_v00 \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}" \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.repo_id=ethanCSL/rollout_groot_rtc_pringles_v00 --dataset.push_to_hub=true \
  --dataset.single_task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.num_episodes=10 --dataset.episode_time_s=60 --dataset.reset_time_s=60 \
  --display_data=true

# pi0.5
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
lerobot-rollout --strategy.type=episodic \
  --inference.type=rtc --inference.rtc.mode=guided \
  --inference.rtc.execution_horizon=20 --inference.rtc.max_guidance_weight=10.0 \
  --policy.path=ethanCSL/openarm_pringles_lerobot_real_pi05_v00 \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}" \
  --rename_map='{"observation.images.body_cam": "observation.images.base_0_rgb", "observation.images.wrist_cam": "observation.images.left_wrist_0_rgb", "observation.images.right_wrist_cam": "observation.images.right_wrist_0_rgb"}' \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.repo_id=ethanCSL/rollout_pi05_rtc_pringles_v00 --dataset.push_to_hub=true \
  --dataset.single_task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.num_episodes=10 --dataset.episode_time_s=60 --dataset.reset_time_s=60 \
  --display_data=true
```

#### Async

Terminal 1, the policy server (keep it running across episodes and evaluations):

```bash
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
python -m lerobot_robot_openarm_umeow.policy_server --host=127.0.0.1 --port=8080
```

Terminal 2, the robot client:

```bash
# SmolVLA
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
python -m lerobot_robot_openarm_umeow.robot_client \
  --server_address=127.0.0.1:8080 \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}" \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --policy_type=smolvla --pretrained_name_or_path=ethanCSL/openarm_pringles_lerobot_real_smolvla_v00 \
  --policy_device=cuda --actions_per_chunk=50 --chunk_size_threshold=0.5 \
  --aggregate_fn_name=weighted_average --fps=30 \
  --num_episodes=10 --episode_time_s=60 --reset_time_s=60 \
  --record_repo_id=ethanCSL/eval_openarm_pringles_real_async_smolvla_v00

# GR00T N1.7
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
python -m lerobot_robot_openarm_umeow.robot_client \
  --server_address=127.0.0.1:8080 \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}" \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --policy_type=groot --pretrained_name_or_path=ethanCSL/openarm_pringles_lerobot_real_gr00t_v00 \
  --policy_device=cuda --actions_per_chunk=16 --chunk_size_threshold=0.5 \
  --aggregate_fn_name=weighted_average --fps=30 \
  --num_episodes=10 --episode_time_s=60 --reset_time_s=60 \
  --record_repo_id=ethanCSL/eval_openarm_pringles_real_async_groot_v00

# pi0.5
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
python -m lerobot_robot_openarm_umeow.robot_client \
  --server_address=127.0.0.1:8080 \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}" \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --policy_type=pi05 --pretrained_name_or_path=ethanCSL/openarm_pringles_lerobot_real_pi05_v00 \
  --policy_device=cuda --actions_per_chunk=50 --chunk_size_threshold=0.5 \
  --aggregate_fn_name=weighted_average --fps=30 \
  --num_episodes=10 --episode_time_s=60 --reset_time_s=60 \
  --record_repo_id=ethanCSL/eval_openarm_pringles_real_async_pi05_v00
```

Use our `lerobot_robot_openarm_umeow.policy_server` / `robot_client`, not lerobot's own.

#### Async + RTC

Terminal 1:

```bash
# SmolVLA
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
python -m lerobot_robot_openarm_umeow.policy_server --host=127.0.0.1 --port=8080 \
  --rtc=true --rtc_execution_horizon=10 --rtc_max_guidance_weight=10.0 --rtc_prefix_attention_schedule=EXP

# GR00T N1.7
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
python -m lerobot_robot_openarm_umeow.policy_server --host=127.0.0.1 --port=8080 \
  --rtc=true --rtc_execution_horizon=8 --rtc_max_guidance_weight=10.0 --rtc_prefix_attention_schedule=EXP

# pi0.5
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
python -m lerobot_robot_openarm_umeow.policy_server --host=127.0.0.1 --port=8080 \
  --rtc=true --rtc_execution_horizon=20 --rtc_max_guidance_weight=10.0 --rtc_prefix_attention_schedule=EXP
```

Terminal 2:

```bash
# SmolVLA
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
python -m lerobot_robot_openarm_umeow.robot_client \
  --server_address=127.0.0.1:8080 \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}" \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --policy_type=smolvla --pretrained_name_or_path=ethanCSL/openarm_pringles_lerobot_real_smolvla_v00 \
  --policy_device=cuda --actions_per_chunk=50 --chunk_size_threshold=0.5 \
  --aggregate_fn_name=latest_only --fps=30 \
  --num_episodes=10 --episode_time_s=60 --reset_time_s=60 \
  --record_repo_id=ethanCSL/eval_openarm_pringles_real_async_rtc_smolvla_v00

# GR00T N1.7
## Pringles model: ethanCSL/openarm_pringles_lerobot_real_gr00t_v00
## Prompt: Pick up the Pringles can with the right arm, hand it to the left arm
## Battery insertion model: ethanCSL/openarm_insertbattery_lerobot_real_gr00t_v02
## Prompt: Pick up the charging station with the left arm, and insert battery in it with the right arm
## Wipe board model: ethanCSL/openarm_wipeboard_lerobot_real_gr00t_v02
## Prompt: Left arm pass eraser to right arm to wipe off the board
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
python -m lerobot_robot_openarm_umeow.robot_client \
  --server_address=127.0.0.1:8080 \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}" \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --policy_type=groot --pretrained_name_or_path=ethanCSL/openarm_pringles_lerobot_real_gr00t_v00 \
  --policy_device=cuda --actions_per_chunk=16 --chunk_size_threshold=0.5 \
  --aggregate_fn_name=latest_only --fps=30 \
  --num_episodes=100 --episode_time_s=12 --reset_time_s=3


# pi0.5
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
python -m lerobot_robot_openarm_umeow.robot_client \
  --server_address=127.0.0.1:8080 \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}" \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --policy_type=pi05 --pretrained_name_or_path=ethanCSL/openarm_pringles_lerobot_real_pi05_v00 \
  --policy_device=cuda --actions_per_chunk=50 --chunk_size_threshold=0.5 \
  --aggregate_fn_name=latest_only --fps=30 \
  --num_episodes=10 --episode_time_s=60 --reset_time_s=60 \
  --record_repo_id=ethanCSL/eval_openarm_pringles_real_async_rtc_pi05_v00
```

<a id="ttrtc-eval"></a>
#### Training-time RTC models (RTC mode `trained`)

These are the models trained with `--policy.rtc_training_max_delay` ([Step 4](#training-time-rtc-smoother-async--rtc)).
They use `.venv-v2` with `~/Stanley_ws/lerobot` on `update_dev` (>= `30ba4d46`). There is no guidance weight or
schedule: the first `inference_delay` actions of the unexecuted tail are held fixed, with the delay capped at the
checkpoint's `rtc_training_max_delay`. Keep `execution_horizon` >= that value.

One-time: `.venv-v2` lacks the robot packages (`openarm_can`, `pinocchio`), so the openarm plugin does not import
in it (checked 2026-12-02). Add them at the versions `.venv` uses:

```bash
cd ~/Stanley_ws/lerobot_openarm
uv pip install --python .venv-v2/bin/python "openarm-can==1.2.8" "pin==3.7.0" "pynput==1.8.2"
```

RTC (`lerobot-rollout`). pi0.5 on the real arm: use async + trained RTC below.

```bash
# SmolVLA
cd ~/Stanley_ws/lerobot_openarm
source .venv-v2/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
lerobot-rollout --strategy.type=episodic \
  --inference.type=rtc --inference.rtc.mode=trained --inference.rtc.execution_horizon=10 \
  --policy.path=ethanCSL/openarm_pringles_lerobot_real_smolvla_ttrtc_v00 \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}" \
  --rename_map='{"observation.images.right_wrist_cam": "observation.images.camera1", "observation.images.wrist_cam": "observation.images.camera2", "observation.images.body_cam": "observation.images.camera3"}' \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.repo_id=ethanCSL/rollout_smolvla_ttrtc_pringles_v00 --dataset.push_to_hub=true \
  --dataset.single_task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.num_episodes=10 --dataset.episode_time_s=60 --dataset.reset_time_s=60 \
  --display_data=true

# GR00T N1.7
cd ~/Stanley_ws/lerobot_openarm
source .venv-v2/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
lerobot-rollout --strategy.type=episodic \
  --inference.type=rtc --inference.rtc.mode=trained --inference.rtc.execution_horizon=8 \
  --inference.queue_threshold=8 \
  --policy.path=ethanCSL/openarm_pringles_lerobot_real_gr00t_ttrtc_v00 \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}" \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.repo_id=ethanCSL/rollout_groot_ttrtc_pringles_v00 --dataset.push_to_hub=true \
  --dataset.single_task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.num_episodes=10 --dataset.episode_time_s=60 --dataset.reset_time_s=60 \
  --display_data=true
```

Async + trained RTC. Terminal 1:

```bash
# SmolVLA
cd ~/Stanley_ws/lerobot_openarm
source .venv-v2/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
python -m lerobot_robot_openarm_umeow.policy_server --host=127.0.0.1 --port=8080 \
  --rtc=true --rtc_mode=trained --rtc_execution_horizon=10

# GR00T N1.7
cd ~/Stanley_ws/lerobot_openarm
source .venv-v2/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
python -m lerobot_robot_openarm_umeow.policy_server --host=127.0.0.1 --port=8080 \
  --rtc=true --rtc_mode=trained --rtc_execution_horizon=8

# pi0.5
cd ~/Stanley_ws/lerobot_openarm
source .venv-v2/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
python -m lerobot_robot_openarm_umeow.policy_server --host=127.0.0.1 --port=8080 \
  --rtc=true --rtc_mode=trained --rtc_execution_horizon=20
```

Terminal 2:

```bash
# SmolVLA
cd ~/Stanley_ws/lerobot_openarm
source .venv-v2/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
python -m lerobot_robot_openarm_umeow.robot_client \
  --server_address=127.0.0.1:8080 \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}" \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --policy_type=smolvla --pretrained_name_or_path=ethanCSL/openarm_pringles_lerobot_real_smolvla_ttrtc_v00 \
  --policy_device=cuda --actions_per_chunk=50 --chunk_size_threshold=0.5 \
  --aggregate_fn_name=latest_only --fps=30 \
  --num_episodes=10 --episode_time_s=60 --reset_time_s=60 \
  --record_repo_id=ethanCSL/eval_openarm_pringles_real_async_ttrtc_smolvla_v00

# GR00T N1.7
cd ~/Stanley_ws/lerobot_openarm
source .venv-v2/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
python -m lerobot_robot_openarm_umeow.robot_client \
  --server_address=127.0.0.1:8080 \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}" \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --policy_type=groot --pretrained_name_or_path=ethanCSL/openarm_pringles_lerobot_real_gr00t_ttrtc_v00 \
  --policy_device=cuda --actions_per_chunk=16 --chunk_size_threshold=0.5 \
  --aggregate_fn_name=latest_only --fps=30 \
  --num_episodes=10 --episode_time_s=60 --reset_time_s=60 \
  --record_repo_id=ethanCSL/eval_openarm_pringles_real_async_ttrtc_groot_v00

# pi0.5
cd ~/Stanley_ws/lerobot_openarm
source .venv-v2/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
python -m lerobot_robot_openarm_umeow.robot_client \
  --server_address=127.0.0.1:8080 \
  --robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 \
  --robot.cameras="{body_cam: {type: opencv, index_or_path: /dev/rs_body, width: 640, height: 480, fps: 30}, wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_left, width: 640, height: 480, fps: 30}, right_wrist_cam: {type: opencv, index_or_path: /dev/rs_wrist_right, width: 640, height: 480, fps: 30}}" \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --policy_type=pi05 --pretrained_name_or_path=ethanCSL/openarm_pringles_lerobot_real_pi05_ttrtc_v00 \
  --policy_device=cuda --actions_per_chunk=50 --chunk_size_threshold=0.5 \
  --aggregate_fn_name=latest_only --fps=30 \
  --num_episodes=10 --episode_time_s=60 --reset_time_s=60 \
  --record_repo_id=ethanCSL/eval_openarm_pringles_real_async_ttrtc_pi05_v00
```

#### Timing report

Every evaluation saves a timing report to `outputs/eval_logs/<date>_<mode>_<policy>/` (table + `report.png`).
Compare runs:

```bash
python -m lerobot_robot_openarm_umeow.eval_report              # latest run of each mode and policy
python -m lerobot_robot_openarm_umeow.eval_report outputs/eval_logs/RUN_A outputs/eval_logs/RUN_B
```

#### Recording the evaluation

The async / async + RTC commands above carry `--record_repo_id=<user>/eval_<name>` (it needs `--num_episodes`):
every evaluation episode is saved as a LeRobot dataset (same features as lerobot-record's), pushed to the Hub once
all episodes have run. The name must start with `eval_`, so a training dataset is never written over. If that eval dataset already exists:

- `--resume=true` adds `--num_episodes` more episodes to it (from the local copy, or downloaded from the Hub);
  a local copy with fewer episodes than the Hub's is refused as stale, and so is a run whose cameras/joints/fps differ.
- without it, a fresh evaluation replaces it: the local copy is deleted at start, the Hub copy only when the new one
  is pushed (it is kept if the run stops early).

A rerun episode (Left arrow) is discarded; a run stopped early stays local, not pushed (`--resume=true` continues
it). `meta/openarm_eval.json` lists each episode's outcome (in Isaac, the task success condition).
`--record_root=<dir>` (named `eval_...`) stores it outside `~/.cache/huggingface/lerobot`. On the real arm,
recording reads the robot every tick (36-53 ms), which slows the control loop; in Isaac the read is free.
`--push_to_hub=false` records locally only (the Hub is neither checked nor written).

**Matched evaluation (Isaac only).** To compare policies on the same can poses for the same simulated time, replace
`--episode_time_s` with `--episode_steps=330 --poses=<poses.json> --results_dir=<dir>`: trial i places the can at
`poses[i]` (checked against the simulator's ground truth; a pose that cannot be applied stops the run), the policy
runs exactly 330 simulation steps, and `<dir>/trials.jsonl` gets each trial's any-step success, stable hand-over and
holding-at-the-end, measured before the return home (`matched_eval.py`). An existing `<dir>` needs `--resume=true`,
which runs only the trials not yet complete. Needs `lerobot_sim_server.py` with its `handover` reply. Example:
`research/generated_data_diagnosis/matched_evaluation/run_eval.sh`.

## Isaac Sim (`--robot.type=openarm_isaac`)

Same commands as the real arm, with `--robot.type=openarm_isaac` in place of
`--robot.type=openarm_umeow --robot.right_port=can0 --robot.left_port=can1 --robot.cameras=...`.
No CAN step, no `YES`.

### Sim Step 1. Start the simulator (terminal 1, keep it running)

```bash
cd ~/Stanley_ws/IsaacLab
conda activate env_isaaclab
./isaaclab.sh -p scripts/tools/lerobot_sim_server.py --enable_cameras --headless \
  --task Isaac-PickUp-RedCube-OpenArm-IK-Abs-v1 --task_mode handover \
  --domain_randomization none \
  --mimic_hdf5 logs/demos/pringles_sim_src_v00.hdf5
```

Wait for `[lerobot_sim_server] ready on 127.0.0.1:5710`. Leave out `--mimic_hdf5` for teleoperation and
evaluation.

### Sim Step 2. Teleoperate in sim (no recording)

```bash
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
lerobot-teleoperate \
  --robot.type=openarm_isaac \
  --teleop.type=openarm_quest \
  --fps=30 --display_data=true
```

### Sim Step 3. Record sim demos (lerobot dataset + Mimic source demos)

```bash
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
lerobot-record \
  --robot.type=openarm_isaac \
  --teleop.type=openarm_quest \
  --dataset.repo_id=ethanCSL/openarm_pringles_lerobot_sim_v00 --dataset.no_stamp=true \
  --dataset.single_task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.num_episodes=20 --dataset.fps=30 \
  --dataset.episode_time_s=120 --dataset.reset_time_s=1 \
  --dataset.streaming_encoding=true --dataset.encoder_threads=2 \
  --display_data=true
```

End each demo with the can in the LEFT hand, then press X.
If the arm stops with `SAFETY HOLD` in sim, add `--robot.max_tracking_error=1.0`.

### Sim Step 4. Generate a synthetic dataset with Isaac Lab Mimic

Stop the sim server first (Ctrl-C), then:

```bash
cd ~/Stanley_ws/IsaacLab && conda activate env_isaaclab

# 4a. Annotate
./isaaclab.sh -p scripts/imitation_learning/isaaclab_mimic/annotate_demos.py \
  --task Isaac-PickUp-RedCube-OpenArm-IK-Abs-Mimic-v1 \
  --task_mode handover --auto --from_states \
  --enable_cameras --headless \
  --input_file logs/demos/pringles_sim_src_v00.hdf5 \
  --output_file logs/demos/pringles_sim_src_v00_annotated.hdf5

# 4b. Generate (with domain randomization)
./isaaclab.sh -p scripts/imitation_learning/isaaclab_mimic/generate_dataset.py \
  --task Isaac-PickUp-RedCube-OpenArm-IK-Abs-Mimic-v1 --task_mode handover \
  --input_file logs/demos/pringles_sim_src_v00_annotated.hdf5 \
  --output_file logs/demos/pringles_sim_mimic_v00.hdf5 \
  --generation_num_trials 500 --num_envs 4 --enable_cameras --headless \
  --enable_domain_randomization --domain_randomization_profile visual

# 4c. Check for jolts no source demo has (~15% of episodes), then run the remove command it prints
./isaaclab.sh -p scripts/tools/check_mimic_demos.py --dataset_file logs/demos/pringles_sim_mimic_v00.hdf5
```

Convert to a lerobot dataset (if 4c flagged nothing, use `pringles_sim_mimic_v00.hdf5`):

```bash
cd ~/Stanley_ws/lerobot_openarm
source .venv/bin/activate
unset PYTHONPATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64
python mimic_to_lerobot.py \
  --hdf5 ~/Stanley_ws/IsaacLab/logs/demos/pringles_sim_mimic_v00_clean.hdf5 \
  --repo_id ethanCSL/openarm_pringles_lerobot_mimic_v00 --push_to_hub
```

If the push fails or you stop it, push the converted dataset again without converting:

```bash
python mimic_to_lerobot.py --repo_id ethanCSL/openarm_pringles_lerobot_mimic_v00 --push_only
```

### Sim Step 5. Train: synthetic only, or co-train sim + real

```bash
# merge real + synthetic (+ sim teleop)
lerobot-edit-dataset --operation.type=merge \
  --operation.repo_ids='["ethanCSL/openarm_pringles_lerobot_real_v00", "ethanCSL/openarm_pringles_lerobot_mimic_v00", "ethanCSL/openarm_pringles_lerobot_sim_v00"]' \
  --new_repo_id=ethanCSL/openarm_pringles_lerobot_real_mimic_v00 --push_to_hub=true

# SmolVLA
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=ethanCSL/openarm_pringles_lerobot_real_mimic_v00 \
  --rename_map='{"observation.images.right_wrist_cam": "observation.images.camera1", "observation.images.wrist_cam": "observation.images.camera2", "observation.images.body_cam": "observation.images.camera3"}' \
  --policy.repo_id=ethanCSL/openarm_pringles_lerobot_real_mimic_smolvla_v00 \
  --batch_size=64 --steps=20000 --policy.device=cuda \
  --output_dir=outputs/train/openarm_pringles_lerobot_real_mimic_smolvla_v00 \
  --job_name=openarm_pringles_lerobot_real_mimic_smolvla_v00 \
  --wandb.enable=true

# GR00T N1.7
lerobot-train --policy.type=groot --policy.base_model_path=nvidia/GR00T-N1.7-3B \
  --policy.chunk_size=16 --policy.n_action_steps=16 \
  --policy.use_relative_actions=true --policy.relative_exclude_joints='["LJ8", "RJ8"]' \
  --dataset.repo_id=ethanCSL/openarm_pringles_lerobot_real_mimic_v00 \
  --policy.repo_id=ethanCSL/openarm_pringles_lerobot_real_mimic_gr00t_v00 \
  --batch_size=64 --steps=20000 --policy.device=cuda \
  --output_dir=outputs/train/openarm_pringles_lerobot_real_mimic_gr00t_v00 --job_name=openarm_pringles_lerobot_real_mimic_gr00t_v00 \
  --wandb.enable=true

# pi0.5
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True lerobot-train \
  --policy.path=lerobot/pi05_base \
  --dataset.repo_id=ethanCSL/openarm_pringles_lerobot_real_mimic_v00 \
  --rename_map='{"observation.images.body_cam": "observation.images.base_0_rgb", "observation.images.wrist_cam": "observation.images.left_wrist_0_rgb", "observation.images.right_wrist_cam": "observation.images.right_wrist_0_rgb"}' \
  --policy.dtype=bfloat16 --policy.gradient_checkpointing=true \
  --policy.repo_id=ethanCSL/openarm_pringles_lerobot_real_mimic_pi05_v00 \
  --batch_size=32 --steps=30000 --policy.device=cuda \
  --output_dir=outputs/train/openarm_pringles_lerobot_real_mimic_pi05_v00 --job_name=openarm_pringles_lerobot_real_mimic_pi05_v00 \
  --wandb.enable=true
```

### Sim Step 6. Evaluate in sim: normal, RTC, async, async + RTC

The simulator from Sim Step 1 (without `--mimic_hdf5`) in terminal 1, then the commands below. Models trained on
`update_dev_v2`: the same commands in `.venv-v2` ([which venv](#which-venv)).

Every command records the evaluation and pushes it to the Hub, as on the real arm (see the table in Step 5). In
Isaac, the `robot_client` dataset's `meta/openarm_eval.json` also stores each episode's task success.

**Normal**:

```bash
# SmolVLA
lerobot-rollout --strategy.type=episodic \
  --policy.path=ethanCSL/openarm_pringles_lerobot_real_smolvla_v00 \
  --robot.type=openarm_isaac \
  --rename_map='{"observation.images.right_wrist_cam": "observation.images.camera1", "observation.images.wrist_cam": "observation.images.camera2", "observation.images.body_cam": "observation.images.camera3"}' \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.repo_id=ethanCSL/rollout_smolvla_pringles_sim_v00 --dataset.push_to_hub=true \
  --dataset.single_task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.num_episodes=10 --dataset.episode_time_s=60 --dataset.reset_time_s=1 \
  --display_data=true

# GR00T N1.7
lerobot-rollout --strategy.type=episodic \
  --policy.path=ethanCSL/openarm_pringles_lerobot_real_gr00t_v00 \
  --robot.type=openarm_isaac \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.repo_id=ethanCSL/rollout_groot_pringles_sim_v00 --dataset.push_to_hub=true \
  --dataset.single_task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.num_episodes=10 --dataset.episode_time_s=60 --dataset.reset_time_s=1 \
  --display_data=true

# pi0.5
lerobot-rollout --strategy.type=episodic \
  --policy.path=ethanCSL/openarm_pringles_lerobot_real_pi05_v00 \
  --robot.type=openarm_isaac \
  --rename_map='{"observation.images.body_cam": "observation.images.base_0_rgb", "observation.images.wrist_cam": "observation.images.left_wrist_0_rgb", "observation.images.right_wrist_cam": "observation.images.right_wrist_0_rgb"}' \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.repo_id=ethanCSL/rollout_pi05_pringles_sim_v00 --dataset.push_to_hub=true \
  --dataset.single_task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.num_episodes=10 --dataset.episode_time_s=60 --dataset.reset_time_s=1 \
  --display_data=true
```

**RTC**:

```bash
# SmolVLA
lerobot-rollout --strategy.type=episodic \
  --inference.type=rtc --inference.rtc.mode=guided \
  --inference.rtc.execution_horizon=10 --inference.rtc.max_guidance_weight=10.0 \
  --policy.path=ethanCSL/openarm_pringles_lerobot_real_smolvla_v00 \
  --robot.type=openarm_isaac \
  --rename_map='{"observation.images.right_wrist_cam": "observation.images.camera1", "observation.images.wrist_cam": "observation.images.camera2", "observation.images.body_cam": "observation.images.camera3"}' \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.repo_id=ethanCSL/rollout_smolvla_rtc_pringles_sim_v00 --dataset.push_to_hub=true \
  --dataset.single_task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.num_episodes=10 --dataset.episode_time_s=60 --dataset.reset_time_s=1 \
  --display_data=true

# GR00T N1.7
lerobot-rollout --strategy.type=episodic \
  --inference.type=rtc --inference.rtc.mode=guided \
  --inference.rtc.execution_horizon=8 --inference.rtc.max_guidance_weight=10.0 \
  --inference.queue_threshold=8 \
  --policy.path=ethanCSL/openarm_pringles_lerobot_real_gr00t_v00 \
  --robot.type=openarm_isaac \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.repo_id=ethanCSL/rollout_groot_rtc_pringles_sim_v00 --dataset.push_to_hub=true \
  --dataset.single_task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.num_episodes=10 --dataset.episode_time_s=60 --dataset.reset_time_s=1 \
  --display_data=true

# pi0.5
lerobot-rollout --strategy.type=episodic \
  --inference.type=rtc --inference.rtc.mode=guided \
  --inference.rtc.execution_horizon=20 --inference.rtc.max_guidance_weight=10.0 \
  --policy.path=ethanCSL/openarm_pringles_lerobot_real_pi05_v00 \
  --robot.type=openarm_isaac \
  --rename_map='{"observation.images.body_cam": "observation.images.base_0_rgb", "observation.images.wrist_cam": "observation.images.left_wrist_0_rgb", "observation.images.right_wrist_cam": "observation.images.right_wrist_0_rgb"}' \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.repo_id=ethanCSL/rollout_pi05_rtc_pringles_sim_v00 --dataset.push_to_hub=true \
  --dataset.single_task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --dataset.num_episodes=10 --dataset.episode_time_s=60 --dataset.reset_time_s=1 \
  --display_data=true
```

**Async**: terminal 2, the policy server:

```bash
python -m lerobot_robot_openarm_umeow.policy_server --host=127.0.0.1 --port=8080
```

Terminal 3, the robot client:

```bash
# SmolVLA
python -m lerobot_robot_openarm_umeow.robot_client \
  --server_address=127.0.0.1:8080 \
  --robot.type=openarm_isaac \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --policy_type=smolvla --pretrained_name_or_path=ethanCSL/openarm_pringles_lerobot_real_smolvla_v00 \
  --policy_device=cuda --actions_per_chunk=50 --chunk_size_threshold=0.5 \
  --aggregate_fn_name=weighted_average --fps=30 \
  --num_episodes=10 --episode_time_s=60 --reset_time_s=1 \
  --record_repo_id=ethanCSL/eval_openarm_pringles_sim_async_smolvla_v00

# GR00T N1.7
python -m lerobot_robot_openarm_umeow.robot_client \
  --server_address=127.0.0.1:8080 \
  --robot.type=openarm_isaac \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --policy_type=groot --pretrained_name_or_path=ethanCSL/openarm_pringles_lerobot_real_gr00t_v00 \
  --policy_device=cuda --actions_per_chunk=16 --chunk_size_threshold=0.5 \
  --aggregate_fn_name=weighted_average --fps=30 \
  --num_episodes=10 --episode_time_s=60 --reset_time_s=1 \
  --record_repo_id=ethanCSL/eval_openarm_pringles_sim_async_groot_v00

# pi0.5
python -m lerobot_robot_openarm_umeow.robot_client \
  --server_address=127.0.0.1:8080 \
  --robot.type=openarm_isaac \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --policy_type=pi05 --pretrained_name_or_path=ethanCSL/openarm_pringles_lerobot_real_pi05_v00 \
  --policy_device=cuda --actions_per_chunk=50 --chunk_size_threshold=0.5 \
  --aggregate_fn_name=weighted_average --fps=30 \
  --num_episodes=10 --episode_time_s=60 --reset_time_s=1 \
  --record_repo_id=ethanCSL/eval_openarm_pringles_sim_async_pi05_v00
```

**Async + RTC**: terminal 2, the policy server:

```bash
# SmolVLA
python -m lerobot_robot_openarm_umeow.policy_server --host=127.0.0.1 --port=8080 \
  --rtc=true --rtc_execution_horizon=10 --rtc_max_guidance_weight=10.0 --rtc_prefix_attention_schedule=EXP

# GR00T N1.7
python -m lerobot_robot_openarm_umeow.policy_server --host=127.0.0.1 --port=8080 \
  --rtc=true --rtc_execution_horizon=8 --rtc_max_guidance_weight=10.0 --rtc_prefix_attention_schedule=EXP

# pi0.5
python -m lerobot_robot_openarm_umeow.policy_server --host=127.0.0.1 --port=8080 \
  --rtc=true --rtc_execution_horizon=20 --rtc_max_guidance_weight=10.0 --rtc_prefix_attention_schedule=EXP
```

Terminal 3, the robot client:

```bash
# SmolVLA
python -m lerobot_robot_openarm_umeow.robot_client \
  --server_address=127.0.0.1:8080 \
  --robot.type=openarm_isaac \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --policy_type=smolvla --pretrained_name_or_path=ethanCSL/openarm_pringles_lerobot_real_smolvla_v00 \
  --policy_device=cuda --actions_per_chunk=50 --chunk_size_threshold=0.5 \
  --aggregate_fn_name=latest_only --fps=30 \
  --num_episodes=10 --episode_time_s=60 --reset_time_s=1 \
  --record_repo_id=ethanCSL/eval_openarm_pringles_sim_async_rtc_smolvla_v00

# GR00T N1.7
python -m lerobot_robot_openarm_umeow.robot_client \
  --server_address=127.0.0.1:8080 \
  --robot.type=openarm_isaac \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --policy_type=groot --pretrained_name_or_path=ethanCSL/openarm_pringles_lerobot_real_gr00t_v00 \
  --policy_device=cuda --actions_per_chunk=16 --chunk_size_threshold=0.5 \
  --aggregate_fn_name=latest_only --fps=30 \
  --num_episodes=10 --episode_time_s=60 --reset_time_s=1 \
  --record_repo_id=ethanCSL/eval_openarm_pringles_sim_async_rtc_groot_v00

# pi0.5
python -m lerobot_robot_openarm_umeow.robot_client \
  --server_address=127.0.0.1:8080 \
  --robot.type=openarm_isaac \
  --task="Pick up the Pringles can with the right arm, hand it to the left arm" \
  --policy_type=pi05 --pretrained_name_or_path=ethanCSL/openarm_pringles_lerobot_real_pi05_v00 \
  --policy_device=cuda --actions_per_chunk=50 --chunk_size_threshold=0.5 \
  --aggregate_fn_name=latest_only --fps=30 \
  --num_episodes=10 --episode_time_s=60 --reset_time_s=1 \
  --record_repo_id=ethanCSL/eval_openarm_pringles_sim_async_rtc_pi05_v00
```

# Tools
## Live URDF and real robot monitor

A tool to check whether urdf match actual robot or not

<img width="1824" height="824" alt="image" src="https://github.com/user-attachments/assets/af0dec35-c635-45ee-8872-3158da4f4dfb" />

```
cd ~/Stanley_ws/lerobot_openarm && env -u PYTHONPATH -u LD_LIBRARY_PATH .venv/bin/python probes/model_gap_v1/live_urdf_sync.py --urdf /home/csl/teleop2synthetic/openarm_csl_description/openarm_bimanual_calibrated.urdf  --package-dir /home/csl/Stanley_ws --web 8765 --side both
```

