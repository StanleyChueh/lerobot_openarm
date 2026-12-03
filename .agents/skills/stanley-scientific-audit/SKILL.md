---
name: stanley-scientific-audit
description: Independently audit Stanley robotics experiments, dataset lineage, RGB/action consistency, statistics or novelty claims. Reproduce saved evidence and give scoped GO/MODIFY/NO-GO decisions. Use for scientific review, not implementation, routine navigation or slides.
---

# Stanley independent scientific audit

Follow AGENTS.md. The parent reviewer owns the verdict; scouts gather evidence.

## Establish scope

Read the request, relevant sfagen handoff and previous review. Verify actual branch,
HEAD, dirty files, configurations and local-only artifacts. Do not substitute an
older remote revision for missing evidence or repeat completed audits without new evidence.
For research context, use the Operating Guide v0.0.6 and relevant Notion records
linked in `docs/agents/SETUP.md`, passing instructions_version="0.0.6" where supported.
If unavailable, continue locally and disclose the gap. Reading context does not authorize writes.

## Apply only relevant checks

- Dataset integrity: pinned revisions, real/synthetic identity, source-capture and
  descendant lineage, duplicates, calibration/evaluation leakage, reused development
  data, train-only normalization and matched source/optimization/compute exposure.
- Geometry and observations: camera frames, calibration provenance, per-camera time
  offsets, physical-time alignment, FK/IK conventions, action horizons and gripper
  chronology. Test relevant temporal corruptions and phase boundaries. Inspect actual
  decoded frames for visual claims; schema/decode success is insufficient.
- Statistics: independently rescore saved predictions/targets, ordering, finite arrays,
  seeds, checkpoint hashes, actual updates, loss denominators and schedules. Preserve
  pairing and recording/target-level dependence; count rejected/missing attempts.
  Report effect sizes, practical thresholds and confidence intervals. Nonsignificance
  is not equivalence; preserve registered gates and unexpected negative findings.
- Novelty: consult primary papers and code for the closest mechanisms and strong
  geometry/rendering/filtering baselines. Identify what differs and a falsifying test.
  Integration, filtering or source curation alone does not establish algorithmic novelty.

## Reproduce independently

Use read-only inspection and bounded authorized analysis. Preserve frozen code,
protocols and outputs. Save reviewer scripts/logs separately in artifacts. Do not
launch new training or generation to replace review of saved results. Missing inputs
produce a partial/incomplete audit, not invented results.
State precisely what was rerun, rescored, visually inspected or merely reported.
For defects provide evidence, reproduction command, consequence, smallest correction
and verification test. Separate confirmed evidence, supported hypotheses and unknowns.

## Report and hand off

Use the requested report path, otherwise local `CODEX_<STUDY>_REVIEW.md`; follow the
repository's restrictions on committing untracked reviews. Tag claims Reproduced /
Partially reproduced / Not established / Invalidated. Give GO/MODIFY/NO-GO only for
the requested gate and recommend the smallest decisive next experiment.
Keep engineering, dataset validity, offline learning, robot success, external-force
validity and novelty separate. Commands are contact proxies, not measured force;
kinematic checks do not establish safe hardware execution.
Return exact report/artifact paths, reviewed SHA, key numerical effects/uncertainty
and material blockers concisely. Update an existing Notion record only when authorized;
preserve original findings, append scoped evidence and verify the write.
