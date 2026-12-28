# Residual RL Implementation Plan

> **SUPERSEDED on 2026-12-24, do not execute.** Task 0 stopped this plan. What was built instead: `docs/superpowers/specs/2026-12-24-residual-rl-design.md`.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a small, bounded residual on top of a frozen VLA in the OpenArm async client, trained from Quest corrections and then RL on the real robot.

**Architecture:** A `residual/` package in the `openarm_umeow` plugin holds arm geometry and limits, joint-state compensation, Quest nudge, episode storage and the learner. One object, `ResidualRun`, plugs them into `robot_client.py`. The policy server is not changed.

**Tech Stack:** Python 3.12, PyTorch, torchvision ResNet-18, pinocchio, LeRobot 0.6.2 at 3f2c29ef, all already in `.venv`.

**Spec:** `docs/superpowers/specs/2026-12-24-residual-rl-design.md`

## Global Constraints

- No robot, CAN or camera access in any task. Every robot session needs the user's separate approval.
- No new dependency. `.venv` has no pytest: tests are scripts in the style of `plugins/tests/test_robot_guard.py` (a `check(name, ok, detail)` function, non-zero exit on any failure).
- Run tests with `env -u PYTHONPATH LD_LIBRARY_PATH=/usr/local/cuda/lib64 .venv/bin/python plugins/tests/<file>.py`. Each finishes in about a minute.
- With no `--residual` flag the client behaves exactly as before.
- Residual: 6 numbers (translation, rotation vector) in the left hand's frame, about `openarm_right_hand_tcp`. Right arm joints 1-7 only.
- Caps: 7 mm and 6 degrees as vector lengths; first robot runs 3 mm and 3 degrees; joint change 0.25 rad (0.12 in first runs); speed 30 mm/s and 30 degrees/s; force 30 N down and 22 N sideways.
- Gate: on when the right gripper has closed and the hands are under 100 mm; off above 120 mm; fade 0.3 s.
- Decisions at 10 Hz, interpolated to the 30 Hz control loop.
- Nothing is uploaded. Data goes to `outputs/residual/` (git-ignored).
- Joint order is interleaved: `RJ1, LJ1, RJ2, LJ2, ...` (`common.MOTOR_KEYS`). Raw motor radians equal URDF angles.
- No code copied from the ResFiT repository (CC-BY-NC).
- Heavy jobs run in a capped `systemd-run --user` unit, only when free RAM is at least the cap plus 8 GB.
- Local commits only, on `research/residual-rl`, and only if the user has agreed to them. Never push.

## Review Focus

1. **One arm stops reporting mid-episode (CAN wedge).** The episode ends, does not count, and the user is told which arm. Test in Task 3.
2. **The battery is dropped but the gripper still closes near the charger.** The residual may switch on; it must stay inside all limits and the episode must still be labelled. Test in Task 3.
3. **The Quest is off, asleep or loses packets while the grip is held.** The nudge holds, then fades after 0.4 s; the arm never jumps. Test in Task 4.
4. **The user presses the wrong label key.** Backspace before the next episode takes the label back. Test in Task 3.
5. **The run is stopped and started again.** Episodes, checkpoint and layout position continue where they were; nothing is overwritten. Test in Task 6.

## Files

All under `plugins/lerobot_robot_openarm_umeow/lerobot_robot_openarm_umeow/` unless a full path is given.

| File | Responsibility |
|---|---|
| `residual/geometry.py` | Kinematics, limits, gate, residual to joints |
| `residual/compensation.py` | Which joint state the VLA is sent |
| `residual/nudge.py` | Quest grip motion to a residual |
| `residual/store.py` | Save and load episodes |
| `residual/learner.py` | Image features, actor, critics, corrections fit, TD3 |
| `residual/fit.py` | Command that fits the residual on stored corrections |
| `residual/run.py` | `ResidualRun`: modes, client hooks, labels, training in the reset |
| `robot_client.py`, `episode_keys.py` | Flags and the few calls into `ResidualRun` |
| `research/residual_rl/*.py` | Offline tools: state gain, demo constants, GR00T drift check, reports, layouts |
| `plugins/tests/test_residual_*.py` | One test script per task |

---

### Task 0: How strongly this checkpoint follows its state

Everything else depends on this number, so it comes first. **Stop and report to the user above 0.8.**

**Files:**
- Create: `research/residual_rl/state_gain.py`, `research/residual_rl/STATE_GAIN.md`

**Interfaces:**
- Produces: `load_model() -> tuple[policy, preprocess, postprocess]` and `predict(frame: dict, state: np.ndarray, seed: int) -> np.ndarray (16, 16)` in absolute joint targets, reused by Task 2.

- [ ] **Step 1: Write `state_gain.py`.** Load the checkpoint with `policy_loading.load_bf16` and the policy server's own pre- and post-processing. Use 60 insertion-phase frames (30 demo, 30 eval), the same noise seed for each pair. Shift one right-arm joint of the state by +0.03 and -0.03 rad with the images unchanged. Gain = shift of the absolute target / shift of the state, at chunk steps 1, 5 and 10. `--self-check` replaces the policy by a fake one with a known gain of 0.6 and asserts that 0.60 comes out.
- [ ] **Step 2: Run `--self-check`.** Expected: 0.60 for every joint.
- [ ] **Step 3: Run it on the model** in a unit capped at 14 GB. Needs 22 GB free RAM: ask the user to close the large browser tab first; do not lower the margin.
- [ ] **Step 4: Write `STATE_GAIN.md`:** median and 5-95 % range per joint. Rule, fixed now: median over the seven joints above 0.8, stop. Otherwise go on; Task 2 makes the final decision.
- [ ] **Step 5: Commit** `research(residual): state gain of the battery checkpoint`

### Task 1: Geometry, limits and gate

**Files:**
- Create: `residual/__init__.py`, `residual/geometry.py`, `research/residual_rl/demo_constants.py`, `residual/demo_constants.json`
- Test: `plugins/tests/test_residual_geometry.py`

**Interfaces:**
- Produces:
  - `Limits(trans_m=0.007, rot_rad=0.1047, joint_rad=0.25, trans_rate=0.03, rot_rate=0.5236, force_down=30.0, force_side=22.0)`, a frozen dataclass; `Limits.first_run()` returns 0.003, 0.0524, 0.12 and the same rates and forces.
  - `ArmModel(constants: dict)` with `right_in_left(q: dict) -> pinocchio.SE3`, `left_rotation(q: dict) -> np.ndarray (3,3)`, `spring_force(sent: dict, measured: dict) -> np.ndarray (3,)` in the world frame.
  - `ArmModel.apply(action: dict, measured: dict, residual: np.ndarray, limits: Limits) -> Applied(action: dict, residual: np.ndarray, dq: np.ndarray, trip: str | None)`. `residual` in the result is what was really applied after every limit. `trip` is `"box"` or `"force"` when the base action alone, with the residual at zero, is already over that limit.
  - `Gate().update(action: dict, distance_m: float, dt: float) -> GateState(on: bool, weight: float, freeze: bool)`.
  - `demo_constants.json`: `steady` (7), `lag_s` (7), `box_min_m`, `box_max_m`, `gripper_closed_raw`, `source` (dataset, revision, frames used).

- [ ] **Step 1: Write the demo-constants tool and its output.** `demo_constants.py` reads `ethanCSL/openarm_insertbattery_lerobot_real_v02` at tag `v3.0`, keeps frames after the first right-gripper close with hands under 100 mm, fits `action - state = steady + lag_s * speed` per right-arm joint (speed over 5 ticks), and stores the box as the 1st to 99th percentile of the right-in-left position plus 10 mm. Expected: `lag_s` between 0.03 and 0.10 for every joint, held-out error below 0.015 rad.

- [ ] **Step 2: Write the failing tests**

```python
q = demo_frame()                                       # one real insertion frame, stored as a constant in the test
r = np.array([0.004, 0, 0, 0, np.radians(4), 0])
out = arm.apply(q, q, r, Limits())
before, after = arm.right_in_left(q), arm.right_in_left(out.action)
check("translation is in the left-hand frame", np.allclose(after.translation - before.translation, r[:3], atol=2e-4))
check("rotation is about the fingertip", np.allclose(pin.log3(after.rotation @ before.rotation.T), r[3:], atol=2e-3))
check("left arm and grippers untouched", all(out.action[k] == q[k] for k in q if k[0] == "L" or k == "RJ8.pos"))
check("zero residual returns the same numbers", arm.apply(q, q, np.zeros(6), Limits()).action == q)
big = arm.apply(q, q, np.array([.02, .02, .02, .5, .5, .5]), Limits())
check("caps are vector lengths", np.linalg.norm(big.residual[:3]) <= .007 + 1e-9 and np.linalg.norm(big.residual[3:]) <= .1048)
check("joint cap", np.abs(big.dq).max() <= 0.25 + 1e-9)
check("force limit reduces only the residual", force_down(pressing.action) <= 30.0 + 1e-6)   # measured 20 mm above the command
check("a base over the force limit is unchanged and reported", (o := arm.apply(over, measured, r, Limits())).action == over and o.trip == "force")
check("a base outside the box is unchanged and reported", (o := arm.apply(outside, outside, r, Limits())).action == outside and o.trip == "box")
```

Gate tests, as a scripted sequence of (gripper, distance): off until closed and under 100 mm; stays on when the gripper opens at release; `freeze` true while the gripper command moves more than 0.05 rad per tick; stays on at 110 mm; off above 120 mm with `weight` falling from 1 to 0 in 0.3 s; never on again in the same episode without a new close.

- [ ] **Step 3: Run it.** Expected: FAIL, module `residual` not found.
- [ ] **Step 4: Implement `geometry.py`.** Two damped least-squares steps (damping 1e-4) from the base pose. For the joint, box and force limits, scale the whole residual by one factor found by bisection, so its direction never changes. Spring force is `lstsq(J.T, KP * (command - measured))` with the follower's own `KPs`.
- [ ] **Step 5: Run it.** Expected: all PASS.
- [ ] **Step 6: Commit** `feat(residual): arm geometry, limits and gate`

### Task 2: State compensation and the check on the real GR00T

This task decides whether the design holds. **Stop and report to the user if it does not pass.** There is no fallback: limiting the running sum was simulated and loses the correction under contact.

**Files:**
- Create: `residual/compensation.py`, `research/residual_rl/check_groot_drift.py`, `research/residual_rl/DRIFT_RESULT.md`
- Test: `plugins/tests/test_residual_compensation.py`

**Interfaces:**
- Consumes: `demo_constants.json`, `ArmModel.apply`, `load_model` and `predict` from Task 0, `research/residual_rl/gap_leftover.npz` (real fitting errors of 27 held-out demos).
- Produces: `StateCompensator(steady: np.ndarray, lag_s: np.ndarray)` with
  - `record(sent: np.ndarray, dq: np.ndarray, dt: float) -> None` after every sent action (right arm, 7 values);
  - `state(measured: np.ndarray) -> np.ndarray`, the seven values the VLA is sent.

- [ ] **Step 1: Write the failing tests** by driving `StateCompensator` with the arm in `research/residual_rl/drift_model.py`: with zero residual, `state(measured)` equals `measured` exactly; with exact constants it keeps 0.6 to 1.2 of the correction for state gains 1.0 and 0.6, free, half blocked and blocked; with the traces of `gap_leftover.npz`, at gain 0.6 and a 0.10 rad correction, at least 90 % of cases keep 0.6 to 1.2.
- [ ] **Step 2: Run it.** Expected: FAIL, module not found.
- [ ] **Step 3: Implement `compensation.py`** with the formula of mode `gap minus lag` in `drift_model.py`, using a history of sent commands.
- [ ] **Step 4: Run it.** Expected: all PASS.
- [ ] **Step 5: Write `check_groot_drift.py`** on the frames of Task 0: 20 chunks in a row with a constant residual of 3 mm and of 7 mm in six directions, the arm simulated as following fully, half and not at all. **Add a real trace from `gap_leftover.npz` to the simulated gap in every case**; a perfect fit proves nothing. Report the kept share of the correction in hand space.
- [ ] **Step 6: Run it** under the memory rule of Task 0.
- [ ] **Step 7: Decide by the rule, write `DRIFT_RESULT.md`.** Pass: at least 90 % of the 7 mm cases keep 0.6 to 1.2, and at least 90 % of the 3 mm cases keep 0.5 to 1.5. Otherwise stop.
- [ ] **Step 8: Commit** `feat(residual): state compensation, checked on GR00T`

### Task 3: Client integration, labels and logging

**Files:**
- Create: `residual/run.py`, `residual/store.py`
- Modify: `robot_client.py` (`_FLAGS`, `run_episodes`), `episode_keys.py` (`init_keyboard_listener`)
- Test: `plugins/tests/test_residual_client.py`

**Interfaces:**
- Consumes: Tasks 1 and 2.
- Produces:
  - `ResidualRun(mode: str, root: Path, limits: Limits, checkpoint: Path | None = None, layouts: Path | None = None)`; `wrap(base_cls) -> type`; `begin_episode(number: int) -> None`; `finish_episode(label: str) -> None`; `during_reset(events: dict, seconds: float) -> None`; `void_reason: str | None`.
  - Modes: `off`, `log` (zero residual), `square` (+3 and -3 mm, every 2 s, ignores the gate), and from later tasks `nudge`, `policy`, `rl`.
  - `EpisodeLog.add_tick(**fields)`, `.add_decision(**fields)`, `.save(label: str, meta: dict) -> Path`; `load_episodes(root: Path) -> list[Episode]`.
  - `init_keyboard_listener(on_terminal_key: Callable[[str], None] | None = None)`.
  - Labels: `s` success, `1` dropped, `2` wrong slot, `3` tilted or not pushed in, `4` other.

- [ ] **Step 1: Write the failing tests** on the fake base client of `test_eval_obs_reuse.py`:
  - flag absent: the class chain and every action are identical to the current client, compared value by value over 300 ticks;
  - `log`: actions identical to the base, one stored tick per action, and the stored `sent` is what `send_action` returned;
  - the observation posted to the server is a new dict; the recorder's observation keeps the true joints;
  - a safety hold (`robot._fault` set) zeroes the residual and voids the episode;
  - `trip == "box"` keeps the residual off for the rest of the episode and voids it; `trip == "force"` keeps it off without voiding;
  - one arm bit-identical for 30 ticks while its command moves: episode ends, `void_reason` names the arm;
  - gripper closed on nothing near the charger: residual stays inside every limit and a label is still required;
  - no next episode without a label; backspace takes the label back; keys from the global listener are ignored.
- [ ] **Step 2: Run it.** Expected: FAIL.
- [ ] **Step 3: Implement.** Class order: Background, Display, Episode, **Residual**, Metrics, Recording. Apply the residual in `_action_tensor_to_action_dict`, using this tick's `tick_observation`. Correct the state in `_post_observation`. Read torque and velocity from `get_motor_health()`. Residual modes require `--record_repo_id` and a terminal, and force `--push_to_hub=false`. The label goes into the recorder's `success` field.
- [ ] **Step 4: Run it, then the existing tests** `test_eval_obs_reuse.py`, `test_robot_guard.py`, `test_return_lag.py`, `test_policy_server_rtc.py` in parallel. Expected: all PASS.
- [ ] **Step 5: Commit** `feat(residual): client hook, labels and episode log`

### Task 4: Quest nudge

**Files:**
- Create: `residual/nudge.py`
- Modify: `residual/run.py` (mode `nudge`)
- Test: `plugins/tests/test_residual_nudge.py`

**Interfaces:**
- Consumes: `JsonUdpReceiver`, `mapped_controller_poses`, `reference_pose` from `quest_input.py`; `ArmModel.left_rotation`.
- Produces: `QuestNudge(receiver, scale=0.25).read(now: float, left_rotation: np.ndarray, current: np.ndarray) -> np.ndarray | None`. `None` means the network is in control.

- [ ] **Step 1: Write the failing tests** with a fake receiver: 28 mm of hand motion gives 7 mm in the matching left-hand direction; at the press the result equals `current`, so there is no jump; world-frame rotation is scaled by 0.25; a 0.25 s packet gap holds the value; after 0.4 s it fades to `None` within 0.3 s and returns only after the grip is released and pressed again; `vr` invalid counts as a gap; a jump of more than 10 cm between packets re-anchors.
- [ ] **Step 2: Run it.** Expected: FAIL.
- [ ] **Step 3: Implement.** Latch the headset reference at the press. The Quest and URDF frames share their axes (checked to 0.001 mm), so only the left-hand rotation is needed.
- [ ] **Step 4: Run it.** Expected: all PASS.
- [ ] **Step 5: Commit** `feat(residual): Quest corrections`

### Task 5: Learner

**Files:**
- Create: `residual/learner.py`
- Test: `plugins/tests/test_residual_learner.py`

**Interfaces:**
- Consumes: `load_episodes`.
- Produces:
  - `encode(images: dict[str, np.ndarray]) -> np.ndarray` of shape (2, 256, 6, 6), float16: right and left wrist crops of 384 x 384 pixels around the fingertips, resized to 192, frozen ResNet-18 up to layer3, average-pooled.
  - `state_vector(...) -> np.ndarray (65,)`: hand pose 9, joint velocity 7 x 3 ticks, torque 7 x 3 ticks, base target relative to the hand 6, previous residual 6, gripper command 1, time since on 1.
  - `Learner(root: Path, seed: int)` with `act(feat, vec, explore: bool) -> np.ndarray (6,)` in units of the caps, `fit_corrections(episodes, steps=3000) -> float`, `warm_up_critics(steps=2000) -> None`, `update(n: int) -> dict`, `save(path)`, `load(path)`.

- [ ] **Step 1: Write the failing tests:** a new actor returns exactly zero; output length is at most 1 for each half; `fit_corrections` uses only steps with the grip held plus uncorrected successful episodes; the reward sits on the last stored step and nothing bootstraps past it; voided episodes are never loaded; save and load give identical actions.
- [ ] **Step 2: Write the toy test.** Hidden 3-D offset, seen only as a noisy vector; an episode succeeds if the residual is within 1.5 mm of it for the last 5 steps; the simulated corrections carry a constant 1.2 mm error. Assert: zero residual at most 10 % success, corrections only at least 30 %, after RL at least 15 points above corrections only. Three seeds, all must pass. If it fails, fix the learner; do not change these numbers.
- [ ] **Step 3: Run both.** Expected: FAIL.
- [ ] **Step 4: Implement.** Squash each half as `v * tanh(|v|) / |v|`. Ten critics with LayerNorm, target from the minimum of two random ones, 3-step returns, discount 0.98, batch 256 (half corrected, half autonomous), critic rate 3e-4, actor rate 3e-5, target rate 0.005, actor every second update. Actor loss `0.1 * -Q / mean(|Q|) + 1.0 * imitation`. Exploration noise 1 mm and 0.5 degrees. The critic's action is the residual that was really applied, not the one requested.
- [ ] **Step 5: Run both.** Expected: all PASS.
- [ ] **Step 6: Commit** `feat(residual): corrections fit and TD3`

### Task 6: Running and training on episodes

**Files:**
- Create: `residual/fit.py`
- Modify: `residual/run.py` (modes `policy` and `rl`), `robot_client.py` (reset)
- Test: `plugins/tests/test_residual_training.py`

**Interfaces:**
- Consumes: `Learner`, `ResidualRun`, `QuestNudge`.
- Produces: `during_reset` trains in mode `rl`: 4 updates per new decision, in batches of 20, checking `events` between batches. Checkpoints in `root/checkpoints/ep_XXXX.pt`, one per 10 episodes. Command `python -m lerobot_robot_openarm_umeow.residual.fit --root R --out F.pt [--critics]`: `fit_corrections` on every corrected episode under R, plus `warm_up_critics` with `--critics`. It is run after the 40 correction episodes, and again after RL on **all** corrections for the comparison's second method.

- [ ] **Step 1: Write the failing tests** with the fake client and toy learner: `policy` never explores, never trains and ignores the Quest; `rl` trains only in the reset; Esc during training stops within 0.5 s; an episode with any correction is marked `assisted` and is never counted in a check; stopping and starting again continues the episode numbers, the checkpoint and the critics; `fit` uses corrections from the RL episodes too, and refuses to overwrite an existing file.
- [ ] **Step 2: Run it.** Expected: FAIL.
- [ ] **Step 3: Implement.** Decisions every third tick, linear interpolation between them, rate limits applied per tick.
- [ ] **Step 4: Run it.** Expected: all PASS.
- [ ] **Step 5: Commit** `feat(residual): policy and RL modes`

### Task 7: Reports, layouts and the comparison

**Files:**
- Create: `research/residual_rl/jump_report.py`, `research/residual_rl/layouts.py`, `research/residual_rl/report.py`, `research/residual_rl/README.md`
- Modify: `residual/run.py` (mode `compare`)
- Test: `plugins/tests/test_residual_report.py`

**Interfaces:**
- Consumes: `load_episodes`, eval logs in `outputs/eval_logs/`.
- Produces:
  - `jump_report.py <run> [<run> ...]`: hand-target step at new chunks against other ticks, in mm, for step 1 of the experiment.
  - `layouts.py --chargers A,B --batteries X,Y --slots 4 --n 40 --seed 0`: writes the test layouts and a separate training list with no shared layout.
  - `compare` mode: three checkpoints per layout, shuffled order, method hidden until the label is given.
  - `report.py <root>`: success with 95 % intervals per method, failure reasons, paired McNemar test for base against final, and a PNG chart.

- [ ] **Step 1: Write the failing tests:** every layout gets each method once; the order differs between layouts; nothing printed before the label names the method; test and training layouts do not overlap; McNemar gives p = 0.0039 for 9 against 0 discordant pairs; assisted and voided episodes are excluded and counted separately.
- [ ] **Step 2: Run it.** Expected: FAIL.
- [ ] **Step 3: Implement**, then run `jump_report.py` on `20261103_135830`. Expected: median 4.1 mm at new chunks and 1.5 mm at other ticks.
- [ ] **Step 4: Write the README** with the exact command for each of the five experiment steps, the stop rules from the spec and the emergency procedure.
- [ ] **Step 5: Commit** `feat(residual): layouts, blind comparison and report`

### Task 8: Whole-system check without the robot

**Files:**
- Create: `research/residual_rl/dry_run.py`, `research/residual_rl/DRY_RUN_RESULT.md`

- [ ] **Step 1: Write `dry_run.py`.** The real policy server with GR00T, and the real client on a fake follower that replays a recorded eval episode's images and joints at 30 Hz, for 5 episodes in mode `rl` with a fake Quest and scripted labels.
- [ ] **Step 2: Run it** under the memory rule of Task 0. Pass: at least 29 Hz on average, 99 % of ticks under 45 ms, at least 1 GB of GPU memory free at the peak, training done inside a 25 s reset, no limit exceeded in the log.
- [ ] **Step 3: Compare with `--residual` absent** on the same replay. Pass: identical actions.
- [ ] **Step 4: Run all residual tests and the existing plugin tests** in parallel groups. Expected: all PASS.
- [ ] **Step 5: Write `DRY_RUN_RESULT.md`** with the numbers, including anything that failed.
- [ ] **Step 6: Commit** `test(residual): full dry run with GR00T`

After Task 8, stop. The first robot run (free space, 3 mm) needs the user's approval.
