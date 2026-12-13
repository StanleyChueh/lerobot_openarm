# REP-1019 setup-fail diagnosis (2026-12-13, from setup/sheets/*.jpg + setup/results.json; dev, not a claim)
G2 (fit "too few views" -> tcp_fallback 5x4x8 cm default box):
- click_alarmclock cfg_R ep8: clock half outside the body-camera image (right border) in frame 0.
- grab_roller cfg_LR ep4: roller runs off the bottom-right border; 2nd arm's grasp end is outside the image, so it became
  a separate obj0 (fallback) instead of an extra grasp of obj1 (roller fit ok 2.6x22.2x2.5).
=> cause: object truncated by the image border (data property), not a SAM miss. Gate correctly flags a wrong proxy.
G3 (finger gap 2.8-2.9 cm > GROW to box):
- place_can_basket cfg_LR ep9, place_object_basket cfg_LR ep7: yellow basket, both "fit (R17+R47)"; box visibly offset/rotated
  ~2-3 cm from the basket; other yellow-basket demos pass. => real fit error; gate correctly flags.
Gate misses (other direction, green but wrong by eye): grab_roller ep3 box floats above roller; place_object_basket LR ep8 box
beside basket; RL ep3 rotated. => G2/G3 are not too strict; if anything too loose.
Flagged demos fed no delivered episode by chance (unflagged demos also got 0 picks: selection.json per_source).

## CORRECTED after probes (probe.log, basket_view.py -> basket_frames.jpg), 2026-12-13
Thumbnail readings above were partly wrong (advisor check):
- click_alarmclock R ep8: clock IS visible, but obj0 mask is empty in all 77 frames: mask0 rule sam2_contact "no finger contact in view"
  -> no prompt -> no mask -> tcp_fallback. DETECTOR/PROMPT failure (not border truncation).
- grab_roller LR ep4: object discovery split one roller into 2 objects; obj0 prompts at (325,451) on the bottom border, SAM scores
  0.25/0.11/0.11, seg_px 0 -> fallback. In ep3 it is one object (24.8 cm). DETECTOR/DISCOVERY failure.
- Baskets (can ep9, object ep7): basket is PUSHED by the arm before the grasp (mask centroid moves 30-35 px f0 -> grasp; passing
  ep3/ep5 do not move). setup_score G3 measures fingers at the grasp against the FRAME-0 pose -> gate does not handle push-then-grasp
  (gate limitation). Also the tracked pose during the push drifts from the basket (red box, ep7 clearly) -> pipeline weakness too.
- "Gates too loose": only place_object_basket LR ep8 (5.9x8.5x21.4, box beside basket) has numbers; others open.

## Fix scoping probes (clock_probe.py, g3_grasp_pose.py), 2026-12-13
- click_alarmclock R ep8: press point projects at u=674 > image width 640 (outside the body camera); only 188 finger px in view;
  R26 press geometry "no prompt". The interaction is out of view -> no detector can segment the touched part.
- grab_roller LR ep4: left grasp point at v=451 of 480 (bottom border); that roller end is out of view.
- Baskets: finger gap is identical at the frame-0 pose and at the tracked pose at the grasp (2.84 / 2.88 cm); the box is not moved
  by the pre-grasp push (fit centre_xy after push differs ~4 cm from the final table pose). Real pipeline error, not a gate artifact.
