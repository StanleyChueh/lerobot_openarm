# REP-1019: sfagen v1.3-rc repeated on RoboTwin source demos 10-19 (2026-12-13)

**Question.** Does the released pipeline (tag `sfagen-v1.3-rc`, ce21a69, no edits) repeat its RoboTwin-50 result
(setup 50/50, generation 49/50, by-eye 49/49 on source demos 0-9) on a different set of source demos?

**Scope.** Demos 10-19 are NOT untouched: the 5 Dec calibration table used them. This is a repeatability test on
different source demos, not an unseen-data test (a verified-disjoint set is TODO P2-3).

## Result (registered rule in `evidence/PROTOCOL.md`, gates unchanged after data)

| | Release (demos 0-9, 12-12) | REP-1019 (demos 10-19) |
|---|---|---|
| Setup gate (G1-G4, own time + 56.9 s rig share <= 900 s) | 50/50 | **46/50** |
| Generation gate (10 eps, quality, ghost 0, wall <= 900 s) | 49/50 | **49/50** |
| Generation median wall | 427 s | **404 s** |
| By-eye (user) | 49/49 accepted | **49/49 accepted** (2 accepted minor defects) |
| End to end | 49/50 | **45/50** -> registered verdict **"most"** (not "nearly all", which needed >= 48) |

Setup time median 261 s, max 655 s. Generation max 850 s (excluding open_microwave).

**Failures.**
- `open_microwave` generation: 3/10 episodes, 1236 s (same known limitation as the release).
- Setup G2 `click_alarmclock` (cfg_R ep8), `grab_roller` (cfg_LR ep4): object fit "too few views" -> default box.
  Cause: the press / grasp point is outside or on the border of the body-camera image (u=674 of 640; v=451 of 480).
- Setup G3 `place_can_basket` (cfg_LR ep9), `place_object_basket` (cfg_LR ep7): fingers 2.8-2.9 cm from the basket box at
  the grasp. Cause: the basket is pushed before the grasp and the box pose does not follow the push (gap identical at the
  frame-0 and tracked pose). Real pipeline error, not a gate artifact.
- The flagged demos fed no delivered episode, **by chance** (unflagged demos also got 0 picks), so the failures are real risks.

**Infra.** `blocks_ranking_rgb/size` first attempts were killed by the 42 GB unit memory cap (recon workers); rerun once
at 54 GB as registered (both pass). First attempts are kept in the run directory.

**By-eye.** `adjust_bottle` (bottle/cup separate) and `beat_block_hammer` (hammer and block blend, 1 of 3 clips) were
first marked defects, then accepted as minor defects by the user (same standard as 12-12). The automatic ghost check
passed both -> recorded as ghost-check misses.

## Follow-ups (TODO page)
Out-of-view interaction (wrist-camera reconstruction or demo self-check), pushed-object motion, box-vs-cylinder proxy
selection (P1-6; adjust_bottle as a test case), then a full run on verified-disjoint demos.

## Files
- `evidence/`: PROTOCOL (append-only), summary.json (per-task rows), gate.json, setup_results.json, user verdicts.
- `diagnosis/`: setup-failure diagnosis, probes and images.
- `drivers/`: verbatim run scripts (copied from the release drivers with path changes only); SHA256SUMS
  (SHA256SUMS.at_launch = hashes registered before launch).

## Reproduce
Worktree at tag `sfagen-v1.3-rc`; data `artifacts/simbench_data/robotwin_unseen/<task>` (RoboTwin demos 10-19);
`bash drivers/run_all.sh` then `bash drivers/rerun_infra.sh` (capped `systemd-run --user` unit, MemoryMax 54G).
