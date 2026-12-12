# Literature check for the current weaknesses (2026-11-12)

This is the standing rule for this branch: check recent work before designing a fix. Each entry records what the paper
shows and what it changed here.

| Weakness | Paper | What it shows | Effect on sfagen |
|---|---|---|---|
| Few source demos | **Real2Edit2Real** (arXiv 2512.19402, CVPR 2026) | 1–5 real demos → 200 generated demos, trained on generated data only; beats 50 real demos (78.8–81.3 % vs 61.3 %) on 4 real tasks. Metric VGGT depth, arm depth re-rendered from the URDF, depth-conditioned video model for head and both wrists. Ablation: depth quality drives output quality. | Few-source generation is a realistic target. Wrist-view depth needs care (here: three options compared on dev T1). Their video model, trained on 7K episodes, is not reproducible here. |
| Wrist views | **Augmentron** (arXiv 2611.09145) | Wrist views from FK + calibrated mount + a calibrated table plane + room cubemap, with real robot and object pixels composited back. | Supports the geometric wrist renderer: the table plane from the body-camera reconstruction, real pixels kept. |
| Wrist views | **WristWorld** (arXiv 2510.07313) | VGGT-based 4D world model generates wrist views from third-person views (CALVIN +3.8 %). | Generative and needs training. Kept as the fallback if the geometric gate fails. |
| Wrist calibration | **Bi-JCR** (arXiv 2505.24819) | Markerless hand-eye calibration of two wrist cameras with DUSt3R + FK, with metric scale. | Fallback for B2. It needs `dust3r` (not installed); our photometric refinement came first. |
| Moved-object appearance | **ConCent** (arXiv 2606.30268) | Projects object shadows on the ground plane as an augmentation. | Shadow transfer listed as an A2 candidate. Not built, because A1 showed pose misalignment dominates. |
| Moved-object appearance | **RoboSplat** (arXiv 2504.13175), **NeRF-Aug** (arXiv 2411.02482) | Replace objects with 3DGS/NeRF models built from dense captures. | We have no dense capture. A2's per-point colour atlas is the lightweight equivalent. A finds the remaining error is object *pose*, which dense models would also fix. |
| Generation without simulation | **DemoGen**; **R2RGen** (arXiv 2510.08547) | Point-cloud editing from 1 demo. Real2Edit2Real notes this does not fit multi-view RGB policies. | sfagen stays RGB-native and multi-camera. |

**Searches:**
- wrist-view generation for manipulation;
- simulation-free demo generation with object relocation;
- markerless eye-in-hand calibration;
- shadow and appearance harmonisation for relocated objects.

**Not read in full:** the papers' own limitation sections, except where quoted.

# Update 2026-11-14 (SIM_BENCHMARK_PLAN S0, Opus 5.5)

Papers read for the benchmark plan (`SIM_BENCHMARK_PLAN.md` §9) and a code-release check made on 2026-11-14
(project pages and the GitHub API).

| Paper | Needs beyond one RGB camera + URDF | Code released? (checked 2026-11-14) | Effect on sfagen |
|---|---|---|---|
| **DemoGen** (arXiv 2502.16932) | depth; point-cloud policy | (not re-checked) | 3-D policies only; not a baseline for 2-D VLAs |
| **R2RGen** (arXiv 2510.08547, RSS 2026) | depth; scanned object templates | **No.** `github.com/r2rgen/R2RGen` holds only `README.md` + `demo.ipynb` (19 KB, last push 2026-04-29); page says "Code (coming soon)" | compare on input requirements only |
| **Real2Edit2Real** (arXiv 2512.19402, CVPR 2026) | 3 cameras; VGGT; video model tuned on ~7K episodes | **Yes.** `github.com/Real2Edit2Real/Real2Edit2Real`, Apache-2.0, last push 2026-08-04 (`editing/`, `videogen/`, `vggt/`, `configs/`); also a Hugging Face page | **Changes §9:** "none of the real-to-real pages links code" is no longer true. A runnable generative baseline exists; whether it runs on RoboTwin (3 cameras: yes) within 24 GB is an open question for the user |
| **R2RDreamer** (arXiv 2606.17040) | depth; tuned image-to-video model | No (project page anonymous, "ICRA 2027 Submission", no code link) | input-requirement comparison |
| **RoboSplat** (2504.13175), **Real2Render2Real** (2505.09601) | dense multi-view capture / object scan + IsaacLab | (not re-checked) | not post-hoc on teleop data |
| **MimicGen** (2310.17596) / **DexMimicGen** (2410.24185) | simulator + digital twin | yes (known) | basis of the R10+M reference arm |
| **Real2Sem2Real** (arXiv 2610.28880, new) | one human RGB video; Gaussian-splat tracking; IsaacSim / MuJoCo rendered robot demos | No ("Paper and code coming soon") | uses a simulator to render; different input class |

Searches: "R2RGen github code release", "Real2Edit2Real github", "R2RDreamer 2606.17040 code", "Real2Sem2Real 2610.28880";
then each project page and `gh api repos/<owner>/<repo>/contents`.

# Update 2026-11-15 (R01 Problem 1: near-singular start poses; Opus 5.5)
Question: how do demo-generation methods retarget the free-space transit vs the contact segments?
| Method | Contact / skill segment | Free-space transit | Source |
|---|---|---|---|
| MimicGen (CoRL 2023) | object-frame segment replayed in Cartesian EE space | linear EE interpolation between segments (scene-unaware; collisions = generation failures) | Isaac AutoData docs "Generation Algorithms" |
| SkillMimicGen / SkillGen (CoRL 2024, arXiv 2410.18907) | skill segment replayed relative to the object | collision-free motion planning to the segment start (held object attached); planning failure = attempt failure | arXiv 2410.18907; isaac-sim.github.io/AutoData skillgen |
| DemoGen (RSS 2025, arXiv 2502.16932) | skill segment transformed with the object (MimicGen strategy) | motion segments re-planned (TAMP-style) | arXiv 2502.16932 |
Consequence for sfagen: enforcing the shifted Cartesian path on transit frames is not required by any of these; they only
keep the contact segment exact. sfagen "pipeline v1" therefore keeps exact IK only on full-shift (contact/hold) frames and
blends the transit in joint space (no planner; collisions are judged by the unchanged mesh-clearance gate). This is
standard practice, not a novelty claim. Joint-space transit avoids Cartesian-path singularities by construction
(RoboTwin start pose all-zero, near-singular; R01).

## R08 (2026-11-19): self-collision safety of generated trajectories, any embodiment
Question: how do demo generators and motion-planning stacks keep generated robot paths free of self/body collision,
and which pair-exclusion and between-frame rules are standard?
- MimicGen (arXiv 2310.17596) checks task success only; SkillMimicGen and MoMaGen (arXiv 2510.18316, Table: Succ/Kin/C-Free)
  add kinematic feasibility and collision-free execution, verified by simulator rollout. DexMimicGen keeps rollouts
  that pass collision predicates in MuJoCo/digital twins. DemoGen (arXiv 2502.16932) adapts MimicGen-style action
  generation with TAMP; no self-collision certificate found in its description (not verified in the method section).
  sfagen has no simulator for real data, so collision must be decided geometrically from URDF meshes.
- MoveIt Setup Assistant disables pairs that are adjacent in the kinematic graph (incl. across zero-shape links),
  always/never in collision, or in collision at the default pose. "Never in collision" is sampled and only
  probabilistic. sfagen keeps the deterministic adjacency exclusion only, and adds one deterministic rule: pairs whose
  relative kinematic path is only one gripper's finger joints (mechanically limited) are skipped.
- Between-frame validity: conservative advancement (Mirtich 1996; articulated CA, ACM TOG 2007 doi 10.1145/1276377.1276396)
  validates joint-space linear motion from static distance queries plus a motion bound; plain sampling gives no formal
  guarantee (Vahrenkamp et al., KIT). sfagen's `swept.py` certificate is of this type: per-joint lever-arm bound on
  point displacement, midpoint distance query, bisection to depth 8, reject on exhaustion.
- Consequence: the R08 rules (adjacency + gripper exclusion, absolute 20 mm free / 2 mm neighbour margins, swept
  certificate on state and command, copied real rows trusted because the source demos are assumed collision-free)
  are standard components; no novelty is claimed for them. Model-space clearance is not physical clearance.
Sources: https://arxiv.org/abs/2310.17596 , https://arxiv.org/pdf/2510.18316 , https://arxiv.org/abs/2502.16932 ,
https://moveit.picknik.ai/main/doc/examples/setup_assistant/setup_assistant_tutorial.html ,
https://doi.org/10.1145/1276377.1276396 , https://h2t.iar.kit.edu/pdf/Vahrenkamp2011.pdf

## R09 (2026-11-19): collision-free planning in demo-generation pipelines; safety-limited workspace
Question: when a translated grasp is unsafe, do generators re-plan the grasp or discard the sample?
- SkillMimicGen / SkillGen (Garrett et al., CoRL 2024, arXiv 2410.18907): keeps each demo's contact skill segment, links skills by
  motion-planned transit/transfer (IK to the segment start, then a joint-space planner; the open-source AutoData version uses cuRobo with
  the held object attached). If planning fails, the attempt is discarded and counted as a failure. The skill segment itself is not
  re-planned. https://arxiv.org/abs/2410.18907 · https://isaac-sim.github.io/AutoData/main/pages/workflows/skillgen/
- MoMaGen (arXiv 2510.18316, ICLR 2026): data generation as constrained optimisation, with hard constraints (reachability, visibility during
  manipulation) and soft ones (visibility while navigating, retraction); samples violating hard constraints are not kept.
  https://arxiv.org/abs/2510.18316
- cuRobo (Sundaralingam et al., ICRA 2023, arXiv 2310.17274): GPU trajectory optimisation, collision-free IK and a geometric planner;
  the standard tool for a planned transit. https://arxiv.org/abs/2310.17274
- Task Space Regions (Berenson, Srinivasa, Kuffner, IJRR 2011): end-effector goals as pose sets (e.g. free yaw about a cylinder's
  axis), the standard way to give a planner grasp freedom.
Implication for sfagen: discarding samples with no certified trajectory is standard practice (SkillGen, MoMaGen), so "positions with no
certified trajectory are excluded and reported" is a defensible claim. Like MimicGen/SkillGen, sfagen copies the contact segment's hand
pose, so when the hand itself is too close at the grasp no transit planner can help. The only general extension is a grasp set
(TSR, e.g. symmetry yaw), which also changes the rendered wrist view. Step B tests whether that adds certified area.

## R17 (2026-11-30): object proxy from demo video (box size + pose), multi-view masks
| Weakness | Paper | What it does | Use here |
|---|---|---|---|
| Wrong / drifting SAM2 masks (shadow, table patch next to the gripper) | **CNOS** (arXiv 2307.11067, ICCVW 2023); **SAM-6D** (arXiv 2311.15707, CVPR 2024); NOCTIS (2507.01463) | Novel-object segmentation as SAM proposals + scoring against the object's rendered templates (semantic, appearance, geometry) | v3.2: proposals scored by IoU to the rendered box estimate + an appearance test against the object's own frame-0 colour (no CAD, no DINOv2) |
| Prompt placement sensitivity of SAM2 | RP-SAM2 (2504.07117); prompt-robustness studies (2412.01240) | Small point shifts change SAM/SAM2 output; box prompts also fragile | v3.2: grid of single-point prompts over the visible estimate instead of 3 points that assume a good estimate |
| Estimate off -> wrong view selection | CosyPose (multi-view refinement); FoundationPose / One View Many Worlds (2509.07978) render-and-compare-and-select; LocaliseBot (2311.08438) multi-view differentiable rendering | Iterative refinement with shared pose over several calibrated views | v3.2: wrist views re-selected around the refined estimate and refitted (2 rounds); cameras from URDF FK |
| Occlusion by robot fingers | Geometrically plausible refinement (2603.20992) notes render-and-compare suffers from finger occlusion | - | v3: depth-aware occlusion (occluder in front of the box only); v3.2 same rule for the wrist-mask robot cover |
| Single-image 3D (alternative) | SAM 3D Objects (Meta, 2025); SAM 3 (concept prompts) | Learned single-image 3D shape / text-prompted tracking | Not used: no metric scale guarantee; text prompts need per-task names. Candidate for non-box (mesh) objects later. |
| SAM multimask granularity (sub-part / face / whole) | SAM (2304.02643) multimask ambiguity; CNOS / SAM-6D proposal scoring | Several valid masks per prompt; the pick must be scored, not taken by overlap with a possibly biased estimate | v3.4/v3.5: object-coloured minus non-object pixels (`colour_score`) among object-like proposals with IoU >= 0.3; v3.5 dropped the "inside the estimate" filter that re-introduced the bias |

## R17b (2026-12-01): little robot in the camera -> end-effector-only cues and key frames
User question: if the robot is barely visible in a dataset's cameras, can the pipeline use only the end-effector (EEF) or key frames?
| Need | Paper | What it does | Use here |
|---|---|---|---|
| Camera extrinsics with only part of the robot visible | **CtRNet-X** (arXiv 2409.10441, ICRA 2025); **RoboPEPP** (2411.17662); FEEPE (2503.14051) | Use only keypoints on the links that are visible (CtRNet-X selects them; RoboPEPP drops low-confidence ones; FEEPE: training-free foundation features + PnP + multi-keyframe optimisation) | R16 body-camera fit uses whole-arm contours; a visible-link / gripper-only residual is the general fallback |
| Extrinsics from the EEF alone | **Kalib** (2408.10562); **CalibAll** (2511.17001) | Track one reference point on the EEF (foundation tracker) + its 3D position from FK -> PnP over time; CalibAll: training-free, offline datasets, temporal PnP then render-based refinement; fails when the gripper leaves the view | Gripper-only calibration from existing demos (no board); only frames with the gripper visible are used (key frames) |
| Eye-in-hand (wrist) camera from fingers only | Valassakis et al. (2111.01245) | Wrist-camera-to-EEF transform from one image showing part of the gripper | Matches R17 wrist rule: fingers rendered densely near the camera (v3.3) |
| Key frames for object reconstruction under occlusion | AGILE (2602.04672); Grasp in Gaussians (2604.12929); HOSt3R (2508.16465) | Pick a few informative frames (largest visible object mask, or stability + diversity over features) before multi-view reconstruction | R17 already uses key frames: frame 0 (object unoccluded), <= 8 pre-grasp wrist frames spread evenly, carried frames gated by appearance |
| EEF-only representation for policies / augmentation | Cloak (2606.22836); SHADOW (2503.00774); Rethinking embodiment dependence (2609.16815) | Mask or render only the gripper (from known geometry) instead of the whole arm | If the arm is mostly out of view, augmentation only needs the gripper rendered correctly |
| Key-pose (waypoint) demonstrations | MimicGen (2310.17596); SkillMimicGen (2410.18907); PPI keypose + pointflow (2504.17784); CP-Gen (2508.03944) | Object-centric segments anchored at grasp / release key poses; object pose needed only at segment starts | Same assumption as sfagen: object pose at grasp key frame, EEF-relative pose copied |
Implication: the R17 object fit does not need the arm to be visible (head frame 0 + wrist-camera views + grasp key frame; the robot is
only an occluder to subtract), so low arm visibility helps it. What needs the robot visible is body-camera calibration (R16, arm
contours); the general fallback is EEF-point / visible-link calibration over key frames (Kalib / CalibAll / CtRNet-X style).

## 2026-12-01: near-body grasps, collision-aware IK (side session, Claude)
- Weakness: object-centric transform keeps the source grasp yaw; near the body the forearm enters the column and the certificate discards the episode. Human demos rotate the grasp (approach yaw vs x: r = -0.85, 50 demos; simbench/results/grasp_strategy/).
- SkillMimicGen / SkillGen (arXiv 2410.18907, CoRL 2025): MimicGen + collision-aware transit planning with cuRobo; failures abandoned. Shipped in Isaac Lab.
- cuRobo (arXiv 2310.17274): GPU batched collision-free IK (>7000 queries/s), minimum-jerk motion generation ~50 ms; sphere robot model; NVIDIA research license.
- PyRoki (arXiv 2505.03728): JAX IK / trajopt / retargeting with reusable capsule collision costs; CPU/GPU; slower than cuRobo when collision-heavy; Python >= 3.12.
- Plan: use these to PROPOSE (free yaw for symmetric objects + collision cost + transit), keep the exact swept mesh certificate as the judge.

## Speed (2026-12-02): generation throughput of comparable generators (from abstracts / project pages; not re-measured)
| Generator | Reported throughput | Notes |
|---|---|---|
| Real2Render2Real (2505.09601) | ~1.3 s per demo (51/min) on 1 RTX 4090, + ~10 min setup | rasterised rendering, no dynamics |
| Real2Sem2Real (2610.28880) | ~2000 episodes / ~2 h on 1 RTX 5090 (~3.6 s/episode) | 3D semantic augmentation |
| DemoGen (2502.16932) | ~0.01 s per trajectory (point clouds); ~10 s video render per trajectory (repo README) | point-cloud editing |
| Real2Edit2Real (2512.19402, CVPR 2026) | ~48.6 s per 20 s episode on 8 x H100 | depth-conditioned video model |
| MimicGen in Isaac Lab (via DemoStream 2610.22020) | ~6-9 s per successful demo | needs a simulator |
sfagen now (measured, see overview / plans/2026-12-02-after-r17-speed-and-all-green.md): per synthetic episode render ~35 s
(R16 select-before-render); per task setup hours (camera ~1-1.5 h per rig once; reconstruct ~7.5 min/demo; R17 box fit
19-55 min/demo Aloha, 8-12 min Franka). Target: setup << 1 h per task, render <= ~5 s per episode on one GPU.

## 2026-12-03 — markerless camera calibration: accuracy and runtime standard (for sfagen rig_calib)
| method | input | accuracy | runtime |
|---|---|---|---|
| EasyHeC (RA-L 2023, arXiv 2305.01191) | RGB masks, differentiable rendering | ~2 mm with 5 views (synthetic) | ~30 s per pose |
| EasyHeC++ (IROS 2024, arXiv 2410.09293) | text-prompted masks, fully automatic | ~3 mm | – |
| Kalib (arXiv 2408.10562) | keypoint tracking video | ~3 mm / 0.5 deg | 3 s of video |
| Hydra (arXiv 2504.20584) | RGB-D, ICP | 5 mm | 0.8 s convergence |
| HECK "Checkerboard No More" (arXiv 2611.41721) | depth + kinematics | 76 % of 25 cameras < 2 cm | 116 s median (8 frames, A6000) |
| SyncHeC (arXiv 2611.02999) | masks + depth | joint extrinsics + time offset | – |
| GISR (arXiv 2405.04890) | silhouettes | better segmentation alone -> much better pose | – |
Lessons used: report metric error (mm on the work surface), not pixels; mask boundary quality limits accuracy (GISR);
estimate time offset jointly (SyncHeC; we fit a per-demo lag).
Standard set (2026-12-03 18:20, before the next runs): median table-plane error <= 3 mm on every test task from the
100 mm-off guess; failures flagged, never silent; <= 10 min wall per camera on 2x RTX 4090 (stretch <= 5 min).
Old pixel targets (Aloha ~1.0 px = 1.3 mm, Franka <= 1.6 px = 4 mm) were inconsistent across resolutions.

## 2026-12-03 (evening) — rig_calib bottleneck study: is SAM2 the bottleneck? (measured, no pipeline change)
| Option | Source | Claimed | Fit for sfagen (measured here) |
|---|---|---|---|
| Efficient-SAM2 | arXiv 2602.08224 (ICLR 2026) | 1.68x on SAM2.1-L, -1.0 J&F SA-V; encoder window routing + sparse memory; needs a trained shortcut + patched SAM2; only B+/L tested; no boundary metric | SAM2 is 18 % (Aloha) / 26 % (Franka) of calibration wall -> <=10 % saving; not in transformers |
| EfficientTAM | arXiv 2411.18933 (ICCV 2025) | ~2x vs SAM2 B+ on A100, SA-V 74.5 vs 74.7 | not in transformers 5.5.4 |
| EdgeTAM | arXiv 2501.07256 (CVPR 2025) | memory attention 8x faster; 16 FPS iPhone | in transformers 5.5.4 (EdgeTamVideoModel): drop-in, weights not downloaded |
| SAM2 vos_optimized | facebookresearch/sam2 (12/2024) | full-model torch.compile, "major" FPS gain | official repo only, not the HF API we use |
| RobotSeg | arXiv 2511.22950 (CVPR 2026) | robot-specific video segmenter, arm/gripper masks, 10 embodiments | candidate if gross misses are segmentation misses (not yet shown) |
| SyncHeC | arXiv 2611.02999 | 0.21 cm, joint time offset | supports estimating the lag jointly / once per dataset |
Measured: SAM2.1-large vs small (masks at the true camera, 6 demos): floor 1.02 vs 1.09 px (Franka stack-two), 1.28 vs 1.22 (Aloha cup); 1.5x slower. Capacity of the segmenter is not the error bottleneck.
EdgeTAM measured (yonigozlan/EdgeTAM-hf, Apache-2.0, 13.9 M params; `--set sam2_model=...`; needs the score-shape fix in segment.py): masks at the true camera, 6 demos, error from coarse start EdgeTAM vs SAM2.1-small: Franka stack-two 1.56 vs 1.57 px, Aloha handover 1.02 vs 1.02, Aloha cup 1.38 vs 1.25, Franka cup 0.53 vs 0.33; segmentation 1.7-2.3x faster. Decision: SAM2.1-small stays default (2 ties, 2 losses; saving ~10-13 % of calibration wall).

## 2026-12-04 — deep research: calibration accuracy and runtime (report: artifacts/reports/Markerless calibration error and speed.md; notes: artifacts/research_notes/Markerless calibration error and speed/)
- Mask-only state of the art ~3 mm (EasyHeC++ 0.30 cm, controlled multi-view poses); SyncHeC mask-only 1.18 cm vs +depth 0.21 cm; nothing reported from passive demos or at ~320x240. No paper repairs masks missing whole parts (they filter: per-link boxes, visibility gating, dropping gripper links, human clip selection).
- Basin: only CalibAll states one (~10 deg / 7.5 cm); global stage = sample hundreds of hypotheses, refine each, rank by a per-pixel-normalised score (MegaPose 520, FoundationPose 504, SurgiPose 324, EasyHeC++ 96).
- Runtime: Kalib ~2 min, SyncHeC ~8 min (RTX 4090), EasyHeC++ ~12 min, EasyHeC 15-32 min; one constant time offset per rig/session (SyncHeC fits it inside the calibration on 60 high-motion frames); 8-60 frames typical.
- Ranked for sfagen (inferences, to be gated): lag once per rig / as fit parameter; 30-60 keyframes; refine-then-rank multi-start with held-out residual; per-pixel in-image-normalised coarse ranking (move_can_pot); stop rerunning SAM2 each round; batched low-res coarse scoring; drop border-cut/gripper links.
- Our caution: "one lag per rig" was rejected for GENERATION quality on 12-02 (Franka held-out 97 -> 95/100); for calibration it must pass its own gate.

## 2026-12-07 — deep research: cross-demo masks and SAM2 speed (report: artifacts/reports/Cross demo masks and SAM2 speed.md; notes: artifacts/research_notes/Cross demo masks and SAM2 speed/)
- Frozen SAM2 as an in-context (reference frame + mask -> target) segmenter: 44.7 1-shot mIoU on PASCAL-5i (FSSAM 2505.14100, Table 11); same-instance transfer 89-95 (PerSAM, SegGPT). Use transfers only to choose among the target's own SAM2 candidates. Local: skillet demo 1 whole pan -> demo 0, cycle IoU 0.986, IoU 0.972 with the whole-pan candidate (current pick = handle, IoU 0.102); a handle reference transfers as a handle.
- Matcher / No-Time-to-Train: prototype scoring of SAM candidates (DINOv2, not cached -> needs approval). No robotics augmentation pipeline pools masks across demos (one search).
- SAM2 speed (HF transformers 5.5.4): memory attention ~70 % of tracking, flash already near peak; torch.compile of apply_rotary_pos_emb_2d only = 1.18-1.29x, bitwise identical on synthetic chunks; max_cond_frame_num 2/4 = further 1.4-1.6x but changes masks; batching objects slower and not exact. Prompt-order issue: the second arm keeps only its frame-0 prompt per chunk (add_inputs replaces the new-input set; the other arm gets tracked at the keyframe first).

## 2026-12-08 — deep research: thin part mask completion (report: artifacts/reports/Thin part mask completion.md; notes: artifacts/research_notes/Thin part mask completion/)
Trigger: r41dev G7 — pot handles out 4/10 (SAM 3 instance only 1.04x the mask: both SAM2 and SAM3 miss handles), caps out ~4/10, hammer heads out 9/10, basket box ~30 deg rotated 7/10, microwave box on the door 4/10.
- Refiners fix edges, not missing parts: HQ-SAM (2306.01567) ThinObject-5K 73.6 -> 89.5 mIoU, 5.0 -> 4.8 FPS, Apache-2.0, HF `SamHQModel` (new weights -> ask). HQ-SAM 2 beta, no paper, worse on thin 'Poles'. SAM2Refiner (2502.09660) no code. CascadePSP/CRM wreck instance AP. Thin failure persists for all (2412.04243, rho ~ -0.92).
- Part vs whole: SAM's own score picks the best mask 44.1 % on DAVIS-585 (SAMRefiner 2502.06756); 1 -> 5 points: 11.4 -> 73.9 mIoU (SAM 2).
- Contact: literature uses it only as soft loss (HOLD, EasyHOI), assignment (DemoGen, R2R2R) or adjacency filter; nobody requires box ⊇ contact. 2411.03555: SAM 2 drops fridge handle even with manual prompts.
- Rigid accumulation: inside-minus-outside vote beats union (Any3DIS 2411.16183: 22.2 vs 17.9 AP); 3 views alone fail (2407.10331). Accumulation cannot add a part no mask ever had -> re-prompt SAM from the projected hull / contacts.
- Yaw: min-area rectangle 12.3 deg vs best-of-criteria 1.35 deg (1910.01701); visibility-aware 3.36 -> 1.73 deg (2302.01034).
- Ranked for sfagen: (1) gripper-frame k-of-n voxel vote, robot pixels unknown; (2) re-prompt from hull + contacts as positive points; (3) contact as hard check; (4) multi-criteria yaw sweep; (5) articulated base/part split. First measure locally: do the missing parts ever appear in any SAM2 carry-frame mask?

## 2026-12-08 - Lightweight 3D proxies for irregular / articulated objects (deep research, after R43 rejected)
Full report: ~/Stanley_ws/lerobot_openarm/reports/Lightweight 3D proxies for objects.md (+ research_notes/ same title).
- Robust hulls (Franco-Boyer 2005, Landabaso SfIS 2008, Tabb 2013, k-of-n) model per-pixel errors, not per-frame rigid shifts;
  looser votes trade inflation for erosion (= our R43 result). Joint pose+shape refinement keeps IoU 0.72-0.78 vs 0.44 with
  fixed noisy poses (FvOR). -> pose-corrected probabilistic hull (per-grasp offset + small per-frame residual, ~1 cm prior).
- Primitive abstraction from images is hours (DBW ~4 h, DPA-Net); from a 3-D grid it is cheap (EMS, Marching-Primitives IoU
  0.870). Table-plane extrusion of an oblique mask is biased ~r*z/(Cz-z) (10-25 cm at the top); only bottom contact pixels safe.
- Articulation: Sturm et al. JAIR 2011 BIC rigid/prismatic/revolute, 0.3 mm/0.15 deg on a microwave with good tracking; slip =
  main failure (Buchanan 2026 4/5) -> fit the grasp-point path, flag roll; press/switch revolute vs prismatic not separable
  (arc deviation 0.1-0.3 mm). Vision-only (FreeArtGS, ArtGS, DigitalTwinArt) 2.7-8 deg, 7-45 min GPU.
- Image-to-3D: SF3D/SPAR3D ~7 GB, 0.3-0.7 s (unscaled; needs alignment); TRELLIS.2 >=24 GB; SAM 3D Objects 12-14 GiB only via
  the MV-SAM3D --low_vram fork, ~50 s/scene. Monocular depth (MoGe-2 ~1-2 GB) usable after table-plane rescale.

## 2026-12-08 - Irregular object proxies from few views (deep research 2; report reports/Irregular object proxies from few views.md)
- Region losses keep a part only where ~40-45 % of views agree (derived from Lipton 2014 F1-thresholding): 1 cm misregistration
  trims a 1 cm handle; enclosure/Tversky moves toward the union (= our 1-1.5 cm inflation). Fix order: register core first,
  freeze the shift, then fit parts; contour (distance-transform chamfer) terms need an overlap term (Kervadec boundary loss).
- Part depth along a ray from near-parallel views is NOT identifiable by any image score: take it from priors - table support
  (CubeSLAM-style ground back-projection), attachment height + gravity, coaxial (caps), mirror pairs (Hong/Ma), surfaces of
  revolution (Wong/Mendonca/Cipolla 2002, 0.8-1.5 % ratio error). Accept parts by held-out grasp views, not pixel BIC.
- Mask failures (leak, handle-only, merged bowls, low contrast) are prompt/instance errors: clean-plate difference gate
  (~1 ms/mask); HQ-SAM 2 (DAVIS 89.8->91.0) does not fix them. SAM 3D only as gated backup with per-axis scale refit.

## 2026-12-08 - Step-0 research round T1/T2/T3/T6 (plan: agent-shared plans/2026-12-08-deep-research-robotwin50.md; notes: ~/Stanley_ws/lerobot_openarm/research_notes/T1..T6*/; Sonnet sweeps, numbers from fetched pages, verify before citing)
- T1 representation: no surveyed augmenter is RGB-only + scan-free + non-generative with object pose edits (DemoGen RGB-D points,
  R2R2R/RoboSplat scans/3DGS, ReBot/MimicGen sim assets, Phantom/Masquerade none). No paper ablates required object-geometry
  accuracy -> run our own box-vs-finer + cm-error ablation. Non-generative disocclusion = clean plate (Omnimatte-style).
- T6 auto gates: no validated GT-free proxy gate; raw SAM IoU overconfident (+0.17); VLM judges ~66-77 % human agreement,
  accept leaky masks -> coarse screen only; calibrate own held-out-view checks on G7 labels (auto_g7.py).
- T2 feed-forward 3-D: MapAnything 2509.13414 takes known K + poses (rel err 0.16 -> 0.05 with K+poses), Apache variant;
  Depth Anything 3 2511.10647 pose-conditioned metric; all assume static scenes; none fixes thin-part depth from near-parallel views.
- T3 tracking: GPE 2407.10331 (RGB + EEF poses + DUSt3R, 9 imgs 0.5-1.4 px, 3 imgs fails) closest; MonoTracker template;
  RGB-only weak on rotation; no passive push-before-grasp detection in the literature (our R47b ECC test is new).

## 2026-12-09 — object side effects at the vacated position (R59)
Weakness: when an object is moved, its old place keeps a ghost: object pixels that leaked into the clean plate, inpainted
footprints of static objects, and the object's colour halo / soft shadow outside its mask.
- ObjectClear (arXiv 2505.22636): removal of objects *with* shadows/reflections; its OBER data derive object-effect masks
  from fixed-camera captures with and without the object. Removal itself is diffusion-based (not allowed here, H2).
- ROSE (arXiv 2508.18633): video object removal with side effects (shadows, reflections, lighting); generative.
- DemoGen (2502.16932) / R2RGen (2510.08547): point-cloud editing; R2RGen reports visual mismatch for large shifts;
  neither handles object side effects in RGB.
Adopted (R59): the effect-mask idea without a generative model: a cross-demo empty-table background of the fixed rig camera
(consistency-gated per demo) and an effect mask = table pixels near the moved object that differ from it.

## 2026-12-10 — E2E-50 ghost failures: masks, neighbour disocclusion, splat holes (R60). ABSTRACT-ONLY check (ids verified via arXiv API; compute = estimates, not measured)
Defect classes from E2E-50 by-eye review: (1) incomplete object masks leave a part at the start spot (hammer head, bottle neck);
(2) vacated pixels of an object touching a neighbour filled with bare table ("bite"; R59-caused, see e2e50 CORRECTION);
(3) holes in the forward-warped object texture.
- (1) SAM 2 (2408.00714) video propagation from a fully visible frame; SAM + optical flow for moving objects (2404.12389);
  CoTracker3 (2410.11831) rigid co-moving points; HQ-SAM (2306.01567) thin parts; Matte Anything (2306.04121) alpha for
  near-transparent objects. All non-generative.
- (2) Flow-edge guided video completion (2009.01835) and multi-reference hole filling (1802.03079): copy real pixels from
  other frames where visible (non-generative part only). SAMEO (2503.06261) amodal masks; scene de-occlusion (2004.02788) mask
  stage. Excluded (generative pixels, H2): ProPainter transformer stage (2309.03897), pix2gestalt (2401.14398), TABE
  (2411.19210), open-world amodal appearance completion (2411.13019).
- (3) Backward (inverse) mapping through the rasterised mesh avoids splat holes; EWA splatting (Zwicker 2001), push-pull
  (Gortler 1996). Softmax splatting (2003.05534) resolves overlaps only.
- Robotics augmentation: DemoGen (2502.16932) and R2RGen (2510.08547) edit point clouds (no RGB fill); Real2Render2Real
  (2505.09601) and RoboSplat (2504.13175) reconstruct full 3D (scan / Gaussian splats); ROSIE (2302.11550), RoboEngine
  (2503.18738), GenAug (2302.06671) use diffusion; MimicGen (2310.17596) uses a simulator.
Adopted (R60): same-demo "after the object left" plate = the static-camera special case of flow-guided completion
(copy real pixels from other frames of the same video), no generative pixels. Mask completion via plate difference
against that plate (existing robust_masks path). Splat holes deferred.

## 2026-12-10 Visual-defect standards for the ghost / by-eye check (search + abstract/HTML read, second-hand numbers)
- Robot augmentation (ROSIE 2302.11550, RoboEngine 2503.18738, RoVi-Aug 2409.03403): no per-frame artifact metric or
  threshold; quality judged by downstream policy success.
- Video object removal: VOR-Bench 2609.16878 human rubric, 1-5 on 3 axes: ORC completeness (5=100 %, 4=90-100 %),
  MBC mask-background blend (5 = blends perfectly), LP logic (1 = hallucinated objects); 5 raters/pair, no pass threshold;
  VLM evaluator VOR-MDSM rho>0.9. PROVE 2605.14534 RC-S: no-reference DINOv2+MMD^2 masked vs background, Kendall tau
  avg 0.59 vs humans, no code found; argues full-reference metrics under-penalise small residues. UnderEraser 2604.01693:
  single 1-5 user score, 50 raters.
- IQA/JND (2509.13150, JPEG AIC-3 2504.06301): JND measured by subjective tests; PSNR/SSIM/LPIPS map poorly to JND.
- Consequence: no published pass threshold exists; our p95 <= 30/255 gate catches clear ghosts only. Candidate rubric:
  VOR-Bench axes with a pre-registered pass bar (user decision).

## 2026-12-10 Task difficulty = RoboTwin 2.0 published per-task success (arXiv 2506.18088, Table 5 / Appendix K Table 10)
ACT Easy (50 clean demos, 100 rollouts) used as the difficulty level for the defect-vs-VLA study. Verified vs Table 5 page text:
adjust_bottle 97, beat_block_hammer 56, click_alarmclock 32, click_bell 58, dump_bin_bigbin 68, grab_roller 94, handover_block 42,
handover_mic 85, hanging_mug 7, lift_pot 88, move_pillbottle_pad 0 (Pi0 Easy: 90, 43, 63, 44, 83, 96, 45, 98, 11, 84, 21).
Unverified (summary of Appendix K; column means match the paper's ACT 29.7 / Pi0 46.4): move_can_pot 22, place_empty_cup 61,
pick_dual_bottles 31, stack_bowls_two 82, open_laptop 56, open_microwave 86, stack_blocks_two 25, press_stapler 31.
Precedent for validating a quality metric with human labels in a top venue: VBench (CVPR 2024), LPIPS (CVPR 2018).

## 2026-12-12 Which objects to vary (multi-object / bimanual)
Report: lerobot_openarm/reports/Choosing which objects to vary.md (notes: research_notes/Choosing which objects to vary/).
Finding: standard practice moves every object in contact (grasped + receptacle receiving a release), each contact segment in its
reference object's frame; untouched objects stay as obstacles. Most methods pick roles by hand (MimicGen object_ref, DemoGen YAML,
R2RGen per-demo labels); automatic: ORION, SparTa, RoboAgent-IJRR (FK + SAM). No method re-poses a hand-held receptacle
independently (battery/charger case). sfagen obj0-only rule (autoconfig.py:234) is below this standard.
