# Model-gap probe v1: amendment 2

Written: 2026-12-01 14:33:01 CST, before any gauge measurement. predictions.json still unopened.
Base rule: PROTOCOL_FROZEN.md, sha256 51ef0a3e698350cf420234b8fca16f4cb7f593cf08fa54c77280adb014b18c75 (unchanged).
Replaces item 1 of PROTOCOL_AMENDMENT_1.md (sha256 74807ae97a6b530df5eb4d0cc27d6a27e369f6ac94b5d76fcdc07229de8d7a35); its items 2-4 stand.

1. Measured holds: episodes 0, 1, 2, 3, 4, 5, plus 6, 7, 8 if time allows. All measured with gauges.
   Episode 0 is re-measured with gauges; the earlier reading stays in measurements.csv, marked "by eye", and is not used in the rule.
   The rule stays min(e over the measured holds), over gauge-measured holds only.
2. Gauge method, the same for every hold (hold lengthened to 62 s with PROBE_EXTRA_HOLD_S=40; same commanded pose):
   - Gap: go/no-go with known-size items (hex keys, drill bits, feeler-gauge stacks) between the right gripper and the post.
     Record the largest size that slides through without touching (go) and the smallest that does not fit (no-go).
     Gap = (go + no-go) / 2; uncertainty = (no-go - go) / 2.
   - Height: the same go/no-go method between the lowest fingertip and the table.
   - Closest part: fingertip, finger top, rail/palm, or other (named).
3. Side video: phone or webcam on a fixed stand at the side of the post, level with the gripper, recording the whole episode,
   with a ruler or printed mm scale against the post in the plane of the gap.
4. Nothing else in PROTOCOL_FROZEN.md changes. predictions.json stays unopened until all planned holds are measured.
