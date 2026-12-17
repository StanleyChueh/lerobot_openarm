"""Speed O: EarlyBuilds stages a part like balanced_select + make_parts would, adopts it only when the later part dir is the
same build input, and rebuilds otherwise (stub build: writes dataset/marker, no LeRobot)."""
import os, shutil, tempfile, unittest
from pathlib import Path
from unittest import mock


def fake_run(root: Path, keys_by_src: dict) -> Path:
    run = root / "run"; g = run / "G"
    for s in ("body", "cache", "candidates"):
        (g / s).mkdir(parents=True)
    (g / "calibration.json").write_text('{"a": 1}'); (g / "rig_plane.json").write_text("{}")
    for src, keys in keys_by_src.items():
        for k in keys:
            for ext in (".npy", ".json", ".fingerprint"):
                (g / "body" / f"{src}_{k}{ext}").write_text(f"{src}{k}{ext}")
    return run


def export_like_balanced_select(run: Path, keep: dict) -> Path:
    from sfagen.parallel_build import SMALL
    g = run / "G"; d = run / "G_export"; (d / "body").mkdir(parents=True)
    for f in SMALL:
        if (g / f).exists():
            shutil.copy2(g / f, d / f)
    for s in ("cache", "candidates"):
        os.symlink(g.resolve() / s, d / s)
    for src, keys in keep.items():
        for k in keys:
            for ext in (".npy", ".json", ".fingerprint"):
                os.link(g / "body" / f"{src}_{k}{ext}", d / "body" / f"{src}_{k}{ext}")
    return d


def stub_build(here, env, cf, g, src, d, multi):
    if src == 7:
        return 1                                   # a failed early build
    (d / "dataset").mkdir(); (d / "dataset" / "marker").write_text(f"{src} {multi}"); (d / "build.log").write_text("ok")
    return 0


class T(unittest.TestCase):
    def test_adopt_match_mismatch_failure(self):
        from sfagen import parallel_build as pb
        with tempfile.TemporaryDirectory() as t, mock.patch.object(pb, "_build_part", stub_build):
            run = fake_run(Path(t), {1: ["a", "b"], 2: ["c"], 3: ["d", "e"], 7: ["f"]})
            eb = pb.EarlyBuilds(run, Path(t), {}, {"G"}, 2, lambda: (0, 10**12), log=lambda m: None)
            eb.submit("G", "cfg", 1, ["a", "b"]); eb.submit("G", "cfg", 3, ["d", "e"]); eb.submit("G", "cfg", 7, ["f"])
            eb.submit("G", "cfg", 9, ["missing"])     # body not rendered: not staged, no exception
            self.assertNotIn(("G", 9), eb.fut)
            ex = export_like_balanced_select(run, {1: ["a", "b"], 2: ["c"], 3: ["d"], 7: ["f"]})   # source 3 lost key e
            plan = {"G": pb.make_parts(ex)}
            done, secs = eb.adopt(plan)
            self.assertEqual(done, {("G", 1)})
            self.assertEqual((ex / "parts/e1/dataset/marker").read_text(), "1 True")
            self.assertFalse((ex / "parts/e3/dataset").exists()); self.assertFalse((ex / "parts/e7/dataset").exists())
            self.assertFalse((run / "_early_parts").exists())

    def test_same_part_detects_small_file_change(self):
        from sfagen import parallel_build as pb
        with tempfile.TemporaryDirectory() as t:
            run = fake_run(Path(t), {1: ["a"]})
            a = export_like_balanced_select(run, {1: ["a"]}); pa = pb.make_parts(a)[0][1]
            shutil.move(str(a), str(run / "A")); pa = run / "A/parts/e1"
            b = export_like_balanced_select(run, {1: ["a"]}); pb_ = pb.make_parts(b)[0][1]
            self.assertTrue(pb.same_part(pa, pb_))
            (pb_ / "calibration.json").write_text('{"a": 2}')
            self.assertFalse(pb.same_part(pa, pb_))


if __name__ == "__main__":
    unittest.main()
