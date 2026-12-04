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
