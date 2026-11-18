from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from markdown_it import MarkdownIt
import numpy as np
import yaml

worktree = Path(sys.argv[1])
destination = Path(sys.argv[2])
destination.mkdir(parents=True, exist_ok=True)
research = worktree / "research/sim_free_augmentation"
sf = research / "sfagen"
run = worktree / "artifacts/simbench_runs/r08_stage1_pairwise"
guard = run.parent / "guard_r08_stage1_pairwise_flags_off"
config = research / "simbench/configs/r08/openarm_pairwise.yaml"
cfg = yaml.safe_load(config.read_text())
source = cfg["variations"]["object_targets"]["source_positions_xy_m"]
start_xy = {int(k): np.array(v) for k, v in source.items()}
starts = np.array(json.loads((sf / "results/v02/planned_targets.json").read_text())["eval_xy_m"])[8:11]
selection = json.loads((run / "selection.json").read_text())
family = Counter()
records = []
targets = []
inputs = {}
for episode in range(10):
    folder = run / f"all/candidates/ep{episode}"
    checks_path = folder / "checks.json"
    manifest_path = folder / "generation_manifest.json"
    checks = json.loads(checks_path.read_text())
    prior = run.parent / f"r08_stage1_openarm_final/all/candidates/ep{episode}/checks.json"
    assert checks.keys() == json.loads(prior.read_text()).keys()
    m = json.loads(manifest_path.read_text())
    assert m["episode"] == episode and m["complete"] and not m["passed"] and m["candidates"] == len(checks)
    for name, sha in m["code_sha256"].items():
        assert hashlib.sha256((sf/"sfagen"/name).read_bytes()).hexdigest() == sha
    for name in (checks_path, manifest_path):
        inputs[str(name.relative_to(worktree))] = hashlib.sha256(name.read_bytes()).hexdigest()
    proofs = [c["swept_clearance"]["failure"] for c in checks.values()]
    assert all(not c["pass"] for c in checks.values()) and all(p == proofs[0] for p in proofs)
    proof = proofs[0]
    assert proof["reason"] == "fixed_start_below_margin" and proof["frame"] == 0
    assert 0 < proof["sample_clearance_m"] < proof["margin_m"] == .020
    records.append({"episode": episode, "rejected": len(checks), **proof})
    for k, c in checks.items():
        family[c["family"]] += 1
        if c["family"] == "object_workspace":
            targets.append(start_xy[episode] + np.asarray(c["shift_m"][:2]))
    assert not list(folder.glob("*.npz"))
assert sum(family.values()) == 516
assert selection["selected"] == 0 and selection["shortfall"] == 100
assert not list((run/"all/body").glob("*.npy"))
prior_pos = json.loads((research/"simbench/results/r08/baseline/selection.json").read_text())["selection"]
initial = np.array(list(start_xy.values()))
baseline = np.array([r["pos"] for r in prior_pos])
density = lambda poses: (np.linalg.norm(poses[None, :, :] - starts[:, None, :], axis=2) < .04).sum(1)
now_counts, v04_counts = density(initial), density(np.vstack((initial, baseline)))
assert now_counts.tolist() == [0, 0, 0] and v04_counts.tolist() == [8, 8, 13]
ranges = np.array([r["sample_clearance_m"] for r in records])*1000
guard_result = json.loads((guard / "guard_result.json").read_text()) if (guard / "guard_result.json").exists() else None
fig, axes = plt.subplots(1, 2, figsize=(11,4.2), constrained_layout=True)
ax = axes[0]
ax.bar(np.arange(10), ranges, color="#387e9b")
ax.axhline(20, linestyle="--", color="#a53c29", label="20 mm required")
ax.set(ylabel="Modeled clearance at frame 0 (mm)", xlabel="Source demonstration",
       title="The copied start rejects every proposal", xticks=np.arange(10), ylim=(0,24))
ax.legend(frameon=False, loc="upper right")
ax = axes[1]
ax.scatter(*(np.array(targets).T * 100), color="#81a5b4", label="Proposed workspace targets", s=10)
ax.scatter(*(initial.T * 100), color="#214b5c", label="Real starts", s=26)
for j, p in enumerate(starts):
    ax.add_patch(plt.Circle(p*100, 4, fill=False, linewidth=1.3, color="#a53c29"))
ax.scatter(*(starts.T * 100), marker="x", color="#a53c29", label="Rear-left eval starts")
ax.set(xlabel="Robot x (cm)", ylabel="Robot y (cm)", title="No synthetic placement qualified", aspect="equal")
ax.legend(frameon=False, fontsize=7, loc="upper right")
fig.savefig(destination/"clearance_and_targets.png",dpi=165)
metrics = {
    "gate": "FAIL", "base_git_sha": "14be040df69ce4d143c03f500c8098aba4d57847", "source_revision": cfg["source"]["revision"],
    "attempts": 516, "by_family": dict(family), "selected": 0, "optimized": 0, "rendered": 0,
    "rear_left_gate": 7.76, "rear_left_counts": now_counts.tolist(), "v04_rear_left_counts": v04_counts.tolist(),
    "first_state_rejections": records, "geometry_hashes": {}, "run_evidence_sha256": inputs,
    "code_sha256": m["code_sha256"], "flags_off": guard_result,
}
sys.path.insert(0, str(sf))
from sfagen.robot import Robot
from sfagen.swept import SweptClearance
r = Robot(cfg["robot"])
verifier = SweptClearance(r, cfg["checks"]["swept_clearance"])
g = verifier.geometry
pairs = []
for i, (a, b) in enumerate(g.pairs):
    A, B = [g.cm.geometryObjects[int(k)] for k in (a,b)]
    pairs.append(dict(pair=[A.name,B.name], links=[r.m.frames[x.parentFrame].name for x in (A,B)], margin_m=float(verifier.margins[i])))
(destination/"robot_pairs.json").write_text(json.dumps(pairs, indent=1))
geom_files = [Path(cfg["robot"]["urdf"]),config,*[Path(x["mesh"]) for x in cfg["robot"]["collision_attachments"]]]
geom_files.extend(Path(x.meshPath) for x in r.col.geometryObjects if x.meshPath and Path(x.meshPath).is_file())
metrics["geometry_hashes"] = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(geom_files))}
(destination/"metrics.json").write_text(json.dumps(metrics, indent=2))
(destination/"inputs.sha256").write_text("".join(f"{h}  {p}\n" for p, h in metrics["geometry_hashes"].items()))
diagnosis = f"""# Revised Stage 1 failed at the copied start pose

The revised planner enforces pair-specific clearance. It rejected **516 of 516** Pringles proposals from ten sources before optimizing a trajectory. The N=100 selector returned **0**. At the three frozen rear-left evaluation starts, the counts within 4 cm were **0, 0, 0**. V04 had **8, 8, 13**, and the revised acceptance gate required a mean of **7.76**.

Every synthetic proposal starts at its source's first pose. In that modeled pose the limiting pair was **right link 4 and the right wrist-mount cable**, with **{ranges.min():.2f}–{ranges.max():.2f} mm** of clearance against a **20 mm** requirement. These were positive gaps. They trigger a margin rejection rather than recording a collision. No trajectory was optimized or rendered because each proposal violates a necessary condition. The counts therefore measure start-pose feasibility, and they say nothing about which targets could clear a different, independently qualified start pose.

![Clearance at each copied start and locations tested around the rear-left targets](clearance_and_targets.png)

## Constraint and verification

Modeled contacts in recorded demonstrations are permitted. The synthetic gate checks float32 states and commands across the entire modeled trajectory, including copied sections, nonadjacent robot links and the payload. An interval passes only if a conservative bound on relative motion establishes positive margin through the interval. Pair policy uses **20 mm** for free-space pairs and **2 mm** for local two-edge neighbors, with **{len(pairs)}** robot pairs and **{sum(p['margin_m']==.002 for p in pairs)}** small-margin pairs. The mount parts are collision-only attachments to the wrist. The interpolation certificate and active clearance repair are tested on fixtures. The run's necessary-condition exit exercised rejection on all real input starts.

Stage 2 transfer remains gated on an OpenArm pass. The modeled cable represents its pinned rigid CAD shape. Physical cable deformation and robot tracking error remain outside the certificate.
"""
if guard_result:
    assert guard_result["pass"] and guard_result["candidates"] == 28 and guard_result["body_identical"] == guard_result["body_files"] == 4
    assert "Ran 83 tests" in (guard/"tests.log").read_text()
    diagnosis += "\nAll **83 tests passed**, including seven new regressions. The flags-off guard matched **28/28 candidate files** and **4/4 body renders**.\n"
diagnosis += "\n[Protocol](protocol.md) · [Metrics](metrics.json) · [Collision pair policy](robot_pairs.json) · [Reproduction](reproduce.md) · [Independent review](independent_review.md) · [Final guard](guard_result.json)\n"
(destination/"README.md").write_text(diagnosis)
(destination/"index.html").write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>OpenArm pair-specific clearance</title><style>body{max-width:980px;margin:2rem auto;padding:0 1.25rem;font:17px/1.55 system-ui;color:#16313a}h1{line-height:1.15}img{max-width:100%}a{color:#096481}</style><main>'+MarkdownIt().render(diagnosis)+'</main></html>')
print(f"Passes: {selection['selected']}/100, attempts {sum(family.values())}, frame 0 gap {ranges.min():.3f}–{ranges.max():.3f} mm")
