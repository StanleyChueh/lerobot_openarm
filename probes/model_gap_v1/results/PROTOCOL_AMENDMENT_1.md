# Model-gap probe v1: amendment 1

Written: 2026-12-01 11:17:55 CST, before any gap/height measurement. predictions.json still unopened.
Base rule: PROTOCOL_FROZEN.md, sha256 51ef0a3e698350cf420234b8fca16f4cb7f593cf08fa54c77280adb014b18c75 (unchanged).

1. Measured holds: episodes 0, 1, 3 (rerun with body_cam, wrist_cam, right_wrist_cam recorded).
   The 9 runs at 11:02-11:10 stay as joint logs only (no gap/height measured).
2. Margin rule: "min(e over all 9 holds)" becomes "min(e over the measured holds)". Nothing else changes.
3. Gap = the narrowest gap found anywhere between the right gripper and the post (feeler gauge or calipers).
   The closest part is identified afterwards from the camera frames and measured joint angles, not by eye.
4. Cause fit: with these holds it is reported as weak/indicative; episodes 6-8 would be needed to separate
   a joint zero from a mount offset.
