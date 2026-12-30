# Shared baseline and task branches

`official-lerobot-quest` is the integration branch (robot execution). `main-pipeline` is the sfagen research branch. The former `main` mirror was archived on 2026-11-16 as `archive/main`.

The shared baseline includes the evaluation fixes originally delivered in `8e43f49` and `21388b0`:
- background observation sending;
- reuse of the recorder's observation;
- timing-option metadata;
- a default observation-similarity threshold of zero, to avoid action-queue starvation during small movements.

Target control rate is `--fps=30`; measure the achieved rate from evaluation logs on each device. These changes do not guarantee a particular hardware rate.

| Branch | What only this branch has |
|---|---|
| `official-lerobot-quest` | The stable robot code: Quest teleoperation, recording, training, evaluation |
| `main-pipeline` | sfagen, the simulation-free data generator, and the evidence for its results (all `research/` results live here) |
| `probe/model-gap-v1` | Live URDF demo: the 3D model against the real robot |
| `research/residual-rl` | Residual RL on the frozen battery GR00T |
| `research/sfagen-speed` | Faster sfagen, not merged: one registered check failed on 7 of 18 tasks (small picture differences) |
| `real-openarm`, `docs/sfagen-visual-walkthrough` | Nothing that `main-pipeline` lacks after `real-openarm` is merged into it: proposed for archive |
| `archive/*` | Finished or replaced work, kept for its history |

**Syncing branches.**
- Every active task branch must contain the current integration baseline.
- Preserve research additions by merging the baseline into existing task branches; avoid rewriting shared history.
- New work starts from `origin/official-lerobot-quest`, or from the research branch it extends.
- Historical `archive/*` refs and the frozen study branches are exempt from baseline synchronization.

**Files.**
- Videos, plots, run logs and evaluation outputs do not go on `official-lerobot-quest`. Research results go to `main-pipeline`.

**READMEs.**
- Only `official-lerobot-quest` carries the robot execution README; `main-pipeline` has its own results/reproduction README.
- Every other branch replaces the root `README.md` with its own purpose, results (with exact commits and dataset revisions) and reproduction commands.
- When the baseline is merged into a task branch, `README.md` will conflict. Keep the task branch's version.

**Before working:**
1. Inspect `git status --short --branch`.
2. Fetch with `git fetch --prune origin`.
3. Inspect `git branch -vv`.

Use one writing device per task branch. On a clean tracking branch, use `git pull --ff-only`; investigate divergence rather than force pushing. Use separate worktrees for concurrent agents, and verify that editable Python installs point at the intended checkout.

**Promoting fixes.**
- Promote general evaluation/runtime fixes to the integration branch and validate them.
- Then merge that baseline into `main-pipeline` when the pipeline needs it.
- Keep force-specific changes and experiment outputs on their task branches.
- Push before handing work to another device, and record the pushed SHA and next step.
- Untracked files are not backed up by a branch push.

**Regression checks.**
- Frequency: `plugins/tests/test_eval_obs_reuse.py` uses a fake robot and sender. It checks observation reuse, read/action thread ownership, and the slow-action fallback.
- Matched evaluation: `research/generated_data_diagnosis/matched_evaluation/tests/`.

No hardware session is part of these checks.
