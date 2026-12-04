"""Build OpenArm description v1.1 (self-contained folder, relative mesh paths) and check it against v1.0.

v1.0 = lerobot_openarm/model/openarm_description.urdf (+ model/meshes): the model every published sfagen dataset used.
v1.1 = v1.0 plus
  - gripper rail shortened to +-76.1 mm (hand.stl from assets/openarm_slide_fix, user measurement 2026-11-19, R10)
  - body camera mount: link openarm_body_camera + fixed joint (from the user's r2r2r description, 2026-11-30)
  - body top cap replaced by the camera mount: body_link0_noshell / body_link0_symp_noshell (r2r2r)
Not taken from r2r2r (unverified, see README): wrist camera mounts, TCP 0.08->0.06 m, gripper_u finger mesh.
usage: python -I build_v1_1.py <r2r2r_description_dir>"""
import hashlib, json, re, shutil, sys
from pathlib import Path

H = Path(__file__).resolve().parent; R2 = Path(sys.argv[1])
V10 = Path("/home/stanley/Stanley_ws/lerobot_openarm/model"); RAIL = H.parent / "openarm_slide_fix/meshes/hand.stl"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731

src = (V10 / "openarm_description.urdf").read_text()
u = re.sub(r'filename="[^"]*?([^/"]+\.stl)"', r'filename="meshes/\1"', src)            # portable relative mesh paths
u = u.replace('meshes/body_link0.stl"', 'meshes/body_link0_noshell.stl"').replace('meshes/body_link0_symp.stl"', 'meshes/body_link0_symp_noshell.stl"')
r2 = (R2 / "openarm_bimanual.urdf").read_text()
cam = re.search(r'\n  <link name="openarm_body_camera">.*?</joint>\n', r2, re.S).group(0)
assert cam.count("<joint") == 1 and 'parent link="openarm_body_link0"' in cam
anchor = '\n  <link name="openarm_left_link0">'; assert u.count(anchor) == 1
u = u.replace(anchor, cam.rstrip("\n").replace("\n        \n", "\n") + "\n" + anchor, 1)
u = u.replace("<robot ", "<!-- OpenArm description v1.1: v1.0 + rail fix (76.1 mm) + body camera mount + noshell body cap. See README.md. -->\n<robot ", 1)

out = H / "meshes"; out.mkdir(exist_ok=True); prov = {}
for n in sorted(set(re.findall(r'filename="meshes/([^"]+)"', u))):
    s = RAIL if n == "hand.stl" else (R2 / "meshes" / n if n in ("body_camera.stl", "body_link0_noshell.stl", "body_link0_symp_noshell.stl") else V10 / "meshes" / n)
    shutil.copyfile(s, out / n); prov[n] = {"from": str(s), "sha256": sha(s)}
(H / "openarm_description.urdf").write_text(u)

# self-check: every joint of v1.0 is unchanged; only the camera joint is new; only the expected meshes changed
J = lambda t: {m.group(1): re.sub(r"\s+", " ", m.group(0)) for m in re.finditer(r'<joint name="([^"]+)".*?</joint>', t, re.S)}  # noqa: E731
j0, j1 = J(src), J(u)
assert set(j1) - set(j0) == {"openarm_body_camera_joint"} and all(j0[k] == j1[k] for k in j0), "kinematics changed"
changed = sorted(n for n in prov if not (V10 / "meshes" / n).exists() or sha(V10 / "meshes" / n) != prov[n]["sha256"])
assert changed == ["body_camera.stl", "body_link0_noshell.stl", "body_link0_symp_noshell.stl", "hand.stl"], changed
(H / "PROVENANCE.json").write_text(json.dumps({"version": "1.1", "base_v1_0": {"urdf": str(V10 / "openarm_description.urdf"), "sha256": sha(V10 / "openarm_description.urdf")},
                                               "r2r2r_urdf_sha256": sha(R2 / "openarm_bimanual.urdf"), "urdf_sha256": sha(H / "openarm_description.urdf"),
                                               "meshes_changed_vs_v1_0": changed, "meshes": prov}, indent=1))
print("ok: joints unchanged except new openarm_body_camera_joint; changed meshes:", changed)
