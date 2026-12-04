# Official enactic/openarm_description v1.0 vs our URDF (2026-12-01)
Official repo commit 80c6b27 (2026-12-01), preset `v1/default_bimanual`, generated with `gen.py` (pip xacro + a stub
ament_index). `official_v1_bimanual.urdf` keeps package:// paths. For the replay, the visuals were stripped (the .dae files are not needed for collision).
- `fkcmp.py`: same joint limits. Every frame from link0 on is offset by a constant 1.414 mm with 0 deg rotation: the arm mount is (0, -/+0.030, 0.697) m, ours (0, -/+0.031, 0.698) m. TCP definitions differ by 16 mm.
- `check_official.py` -> `official_contact.json`: 10 real Pringles demos, R10 column depth of the right gripper:
  demo 5: ours -4.4, official -4.5 mm (3 frames each); demo 8: ours -6.6 (11 frames), official -8.8 mm (13 frames); v1.1 +2.0 / -6.6.
  Official body collision = 6 convex parts; the column is the same 60x60 mm box as ours. The official hand rail is still +-84.1 mm.
Conclusion: the false body contact is not caused by our custom URDF.
