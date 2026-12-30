"""Body camera for live_urdf_sync.py: newest JPEG from a thread, plus a start-up check that the camera still points where
it did when body_cam.json was fitted (it had tilted 1 deg = 11 px within a day). Self-check: python body_cam.py"""
import json, threading
from pathlib import Path

import cv2, numpy as np
from scipy.spatial.transform import Rotation

BACKGROUND_ROWS = 90  # px; above the table edge: floor and cabinet, which do not move with the table or the task


def rotation_since(reference: np.ndarray, now: list, K: np.ndarray):
    """(R, inliers, px): R turns old camera rays into new ones. A knocked camera turns in place, so rotation only.
    now: pictures from one camera pose; their matches are pooled (one alone gave too few when the light had changed)."""
    sift = cv2.SIFT_create(4000, contrastThreshold=0.01); even = cv2.createCLAHE(3, (8, 8)); mask = np.zeros(reference.shape[:2], np.uint8); mask[:BACKGROUND_ROWS] = 255
    (ka, da), *views = [sift.detectAndCompute(even.apply(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)), mask) for im in (reference, *now)]; pairs = []
    for kb, db in views:
        if da is not None and db is not None and len(kb) >= 2:
            pairs += [(ka[p[0].queryIdx].pt, kb[p[0].trainIdx].pt) for p in cv2.BFMatcher().knnMatch(da, db, k=2) if p[0].distance < 0.8 * p[1].distance]
    if len(pairs) < 12:
        return np.eye(3), len(pairs), 0.0
    a, b = np.array(pairs).transpose(1, 0, 2)
    ra, rb = (np.c_[p, np.ones(len(p))] @ np.linalg.inv(K).T for p in (a, b))
    ra, rb = (r / np.linalg.norm(r, axis=1, keepdims=True) for r in (ra, rb))

    def kabsch(i):
        U, _, Vt = np.linalg.svd(rb[i].T @ ra[i]); return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt

    def error(R):
        p = ra @ R.T @ K.T; return np.linalg.norm(p[:, :2] / p[:, 2:] - b, axis=1)

    rng = np.random.default_rng(0)
    best = max((error(kabsch(rng.choice(len(a), 2, replace=False))) < 2 for _ in range(1500)), key=np.sum)
    return (kabsch(best) if best.sum() >= 12 else np.eye(3)), int(best.sum()), float(np.median(np.linalg.norm(b - a, axis=1)[best])) if best.any() else 0.0


class BodyCam:
    def __init__(self, config: Path, recording=None):
        c = json.loads(Path(config).read_text()); fx, fy, cx, cy = c["K"]
        self.c, self.recording, self.jpg, self.error = c, recording, None, None
        self.K, self.T, self.note = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), np.array(c["T_base_camera"], float), ""
        self._stop, self._thread = threading.Event(), None
        if recording is not None:
            self._follow(recording.first_pictures()); print(f"[cam] {self.note}", flush=True)
        else:
            self._thread = threading.Thread(target=self._run, daemon=True); self._thread.start()

    def stop(self):  # a V4L2 read still running at interpreter exit aborts Python
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)

    def _run(self):
        checked = False
        while not self._stop.is_set():  # reopen after an unplug; the page keeps working without the camera
            cap = cv2.VideoCapture(self.c["device"], cv2.CAP_V4L2)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.c["width"]); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.c["height"])
            n = 0
            while not self._stop.is_set():
                ok, im = cap.read()
                if not ok:
                    break
                n += 1
                if im.shape[:2] != (self.c["height"], self.c["width"]):
                    self.error = f"camera gives {im.shape[1]}x{im.shape[0]}, not the calibrated size"; break
                if n >= 15 and not checked:  # exposure has settled
                    checked = True
                    try:
                        self._follow([im])
                    except Exception as e:  # a failed check must not cost the picture
                        self.note = f"camera-moved check failed ({type(e).__name__}); using the saved pose"
                    print(f"[cam] {self.note}", flush=True)
                self.jpg = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(); self.error = None
            cap.release(); self.jpg = None
            if self._stop.is_set():
                return
            self.error = self.error or f"no picture from {self.c['device']} (in use or unplugged?)"
            self._stop.wait(1.0)

    def _follow(self, ims):
        ref = cv2.imread(self.c["reference_image"])
        if ref is None:
            self.note = "no reference picture; using the saved camera pose"; return
        R, n, px = rotation_since(ref, ims, self.K); deg = np.degrees(np.linalg.norm(Rotation.from_matrix(R).as_rotvec()))
        if n < 12 or deg > 5:
            self.note = f"camera-moved check not possible ({n} matches, {deg:.1f} deg); using the saved pose"; return
        self.T = self.T.copy(); self.T[:3, :3] = self.T[:3, :3] @ R.T
        self.note = f"camera has turned {deg:.2f} deg ({px:.0f} px) since its calibration; corrected ({n} background points)"

    def info(self) -> dict:
        return {"K": [*self.K[[0, 1], [0, 1]], *self.K[:2, 2]], "size": [self.c["width"], self.c["height"]], "T": self.T.tolist(), "note": self.note, "error": self.error}


if __name__ == "__main__":  # turn a picture by a known rotation and recover it
    cam = json.loads(Path(__file__).with_name("body_cam.json").read_text()); fx, fy, cx, cy = cam["K"]
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]); im = cv2.imread(cam["reference_image"]); true = Rotation.from_rotvec([-0.017, 0.004, 0.003]).as_matrix()
    R, n, _ = rotation_since(im, [cv2.warpPerspective(im, K @ true @ np.linalg.inv(K), (640, 480))], K)
    err = np.degrees(np.linalg.norm(Rotation.from_matrix(R @ true.T).as_rotvec())); assert n >= 12 and err < 0.05, (n, err)
    print(f"OK: known 1 deg turn recovered to {err:.3f} deg from {n} points")
