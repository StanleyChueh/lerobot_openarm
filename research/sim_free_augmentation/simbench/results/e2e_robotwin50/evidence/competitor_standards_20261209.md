# Competitor standards: setup cost, generation time, task coverage (2026-12-09)
V = verified (read in arXiv PDF/HTML full text, pdftotext); S = secondary (search snippet / abstract page only). "NR" = not reported.

## DemoGen (2502.16932) V
- Setup/task: NR in hours. Needs single-view RGBD, a fixed camera, SAM masks of manipulated objects on first frame (Sec. IV), manual split into motion/skill segments by object-centric index (Sec. IV-B). Calibration implied (point cloud in robot frame), time NR.
- Generation: 0.01 s per trajectory computation (Intro; Sec. VI-A "Generation cost"); 0.00015 s per obs-action pair; whole dataset 22.0 s. Hardware NR. MimicGen comparison there is an estimate (2.1 s/pair, 83.7 h dataset, +20 s/traj human reset) - authors' estimate, not measured.
- Coverage: 8 sim tasks (MetaWorld-adapted; Table I) + 8 real tasks on 3 platforms (Table II; 1 bimanual humanoid = Fruit-Basket). 1 source demo per task. Limitations (end of Sec. VIII): needs segmented point clouds, not for tasks without spatial generalization, visual mismatch (Sec. V-B). Task failures/exclusions not tabulated; Dex-Coffee 40.0 %, Dex-Drill 55.6 % reported.
- Inputs: depth/point cloud, segmentation, no simulator.
- Trials: sim 3 seeds (Table I); real 5 repetitions per evaluated configuration, 530 rollouts total (Table III). Avg 74.6 % vs 11.0 % source-only.

## MimicGen (2310.17596) V
- Setup/task: human annotates object-centric subtask sequence (Assumption 2) and needs object pose per subtask; annotation time NR. Source demos: 10 per task (Sec. 6), 25 for Mobile Kitchen.
- Generation time/episode: NR in main text (only success rates of generation, App. P). Real: 82.3 % (Stack, 243 attempts), 52.1 % (Coffee, 192 attempts) (Sec. 6.4).
- Coverage: 18 tasks (12 sim families, 36 variants, 50K+ demos), 2 real tasks (Stack, Coffee). Limitations App. D: quasi-static, rigid, known subtask sequence, linear interpolation, no collision guarantee. Failure cases: Factory Gear D1 8.2 % generation rate.
- Inputs: simulator for sim tasks; object pose estimation in real.
- Trials: 3 seeds sim; real 50 evaluations (Stack 36 %, Coffee 14 %).

## DexMimicGen (2410.24185) V
- Setup/task: manual subtask segmentation per arm (heuristics or human annotation, Sec. IV-D); time NR. Real: digital twin built per task (Sec. VI-D), pose estimation via GroundingDINO + depth.
- Generation time: NR (data generation success rates reported). 
- Coverage: 9 sim tasks (3 embodiments), 60 source demos total, 21K demos; 1 real task (Can Sorting; 4 source demos, 40 generated). Real result 90 % vs 0 % with 10 trials per cup (red/blue).
- Inputs: simulator (RoboSuite), digital twin for real.
- Trials: 3 seeds sim; 10 trials per cup real.

## SkillMimicGen / SkillGen (2410.18907) V
- Setup/task: ~3-10 source demos with skill start/end annotation (Sec. 3); "less than 4 minutes per task" to collect 10 HITL-TAMP source demos (Sec. 6.2). Needs motion planner (TRAC-IK), segmented point-cloud collision checking (Sec. 4).
- Generation time: NR per episode (App. mentions throughput qualitatively).
- Coverage: 6 sim tasks (18 variants), 3 real data-gen tasks + 1 sim-to-real (Sec. 6.3). Limitations Sec. 7/App. C: fixed skill sequence, object pose at each skill start, rigid quasi-static; best with HITL-TAMP source data.
- Inputs: simulator (robosuite/MuJoCo), FoundationPose in real, depth camera.
- Trials: real 20 rollouts; sim 50 rollouts per checkpoint (App.).

## Real2Render2Real (2505.09601) V
- Setup/task (App. 9.5, Table 6): scan 1 min, demo <10 s, GARField seg 2 min, 3DGS 1 min, 4D-DPM tracking 3 min, SuGaR meshify 2 min, IsaacLab import 1 min = about 10 min (Fig. 2 caption: "upfront time of 10 minutes"). Human part: smartphone scan + one video; rest compute (4090).
- Generation: 51 demos/min on one RTX 4090 (about 1.2-1.3 s/demo), vs 1.7/min teleop (Sec. 4.2); 1000 demos in 13.97-38.22 min per task (Table 7). Uses IsaacLab for rendering/IK only, no dynamics.
- Coverage: 5 real tasks on ABB YuMi (incl. 2 articulated, 1 bimanual), 1,050 real evals. Limitations (Sec. 7): no deformables, no non-prehensile, no collision awareness, no physics.
- Inputs: smartphone RGB scan + RGB demo video, meshes by reconstruction, IsaacLab renderer.
- Trials: 15 trials per task per setting (Sec. 9 line ~612).

## Real2Edit2Real (2512.19402) V
- Setup/task: NR. Needs a 3D-reconstruction model fine-tuned (Metric-VGGT: 20 h on 8 H100) and a video diffusion model (60 h on 8 H100) - amortised, task-agnostic. Per-task motion/skill segments defined manually (Alg. 1).
- Generation: 48.6 s per 20 s 30-FPS episode on 8 H100 (Sec. 4.1).
- Coverage: 4 real tasks (single and dual arm), 1-5 source demos, 200 generated; limitations Sec. 12: video generation is the bottleneck, articulated and deformable objects generalize poorly. Uses a generative video model (our excluded class).
- Trials: not located in text I extracted (NR).

## RoboSplat (2504.13175) V
- Setup/task: multi-view scene images + 1 demo; 3DGS reconstruction, URDF-based robot alignment, keyframe heuristic extraction, grasp annotation. Time NR.
- Generation: 0.64 s per demo average (8 processes on one RTX 4090; Table I; Sec. V-B), more than 29x faster than real collection.
- Coverage: 5 real tasks (Pick Object, Close Drawer, Pick-Place-Close, Dual Pick-Place, Sweep). Limitations (Sec. VI): no deformables, no physics, contact-rich/dynamic unsuitable.
- Inputs: RGB multi-view + depth prior (Depth Anything) + URDF. No simulator. Closest to our input set.
- Trials: 30 per evaluation setting.

## RoboTwin 2.0 (2506.18088) V
- Setup/task: object library 731 objects annotated (one-time); per task an MLLM writes the expert code and iterates in simulation (up to 5 iterations, 10 simulation trials per iteration, Sec. 2.1). Human time per task NR.
- Generation: time per episode NR in text. 50 tasks, 100K+ expert trajectories. Code-gen ASR 71.3 % (R2.0 + multimodal feedback, Table 1 on 10 tasks; vanilla 62.1 %).
- Real: 4 tasks, 10 real demos + 1000 synthetic; eval 100 rollouts (Easy/Hard, sim benchmark); real trial count NR.
- Inputs: simulator + assets + URDF.

## Others found
- CP-Gen (2508.03944) V (HTML): 1 source demo, manual keypoint + skill-segment annotation (Sec. 3, 6), manual digital twin for real tasks (Sec. 5.2), sim required. 16 sim + 4 real tasks. Trials: 3 seeds x 50. Generation time/hardware NR.
- R2RGen (2510.08547) V: simulator-free, 8 tasks (2 bimanual) + 2 auxiliary, annotation under 60 s per demo (Sec. III-B), iPad object scan (time NR), RGB-D point clouds, 1 source demo. Generation time NR. Avg 40.3 % vs 3.4 %.
- BiDemoSyn (2512.09297) V (first 100k chars): simulator-free bimanual, 1 real demo/task, 6 real tasks, 30 real trials/task, about 5 s per demo (includes manual repositioning), hardware NR. Limits: quasi-static, deformable/articulated weak.
- PAD (2509.20286), MonoDuo (2605.29298): seen only in search snippet (S), not read.

## Existence check
- Real2Sem2Real 2610.28880: EXISTS (arXiv abs page, submitted 20 Oct 2026; Strong et al.). One monocular RGB human video per task, 4 tasks, 2 real robots, IsaacSim/MuJoCo, over 2,000 episodes in about 2 h (S: abstract page only). Uses a simulator, so not sim-free. Setup time NR on page.
- DemoStream 2610.22020: EXISTS (arXiv abs page, Garrett, Jawale, Ramos; submitted 15 Oct 2026): TAMP-based batched demo generation, "66 demos per hour" real-world collection (S: abstract only). TAMP/simulation based, not a sim-free augmentation competitor.

## Caveats
- Not read: appendices for MimicGen generation throughput, R2E2R trial counts, RoboTwin real trial counts, BiDemoSyn appendix (final 63k chars).
- Per-task human setup minutes are almost never reported except R2R2R (about 10 min total), R2RGen (<60 s annotation), SkillGen (<4 min to collect 10 source demos).
