"""Camera hand tracking as a virtual Quest: drive OpenArm with bare hands, no headset.

A webcam on the robot body looks at the operator, who stands facing the robot. MediaPipe tracks both
hands; each hand is sent to the openarm_quest teleop as if it were a Quest controller held in that hand
(same UDP JSON, localhost:5006), so the IK, the safety states, precision / screw modes and lerobot-record
are all unchanged. Stop the Quest app first: only one sender may feed the port.

    .venv-handcam/bin/python plugins/lerobot_teleoperator_openarm_quest/lerobot_teleoperator_openarm_quest/hand_camera.py --camera /dev/video6

then lerobot-record / lerobot-teleoperate with --teleop.type=openarm_quest as usual.

Mapping ("you are the robot", as with the Quest): your right hand drives the robot's right arm, moving
your hand toward the robot moves the gripper forward, and from X on the gripper turns as your hand turns,
as if held rigidly in it. Watched from the front, left / right therefore look mirrored.
Thumb-index pinch closes that gripper. A hand out of view = that arm holds; it re-anchors where the hand
reappears (the clutch: drop the hand, move it, bring it back).

Both thumbs up for 1 s = X. Keys (preview window focused): x = the Quest's X (start, 2nd = return home + save; it fires once BOTH
hands are in view), y = discard, a = precision / screw lock, b = normal, q = quit.

Depth comes from one camera (hand size), so it is noisier than left / right / up / down.
"""

import argparse
import json
import os
import re
import socket
import time

import cv2
import numpy as np

WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP = 0, 4, 5, 8, 9, 17
# shortcut: assumed webcam horizontal FOV; only scales the depth (toward / away) motion. Calibrate if that feels off.
HFOV_DEG = 70.0
PINCH_OPEN_M, PINCH_CLOSED_M = 0.09, 0.025  # thumb-index tip distance -> trigger 0 .. 1
_IDENTITY = {"x": 0.0, "y": 0.0, "z": 0.0, "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0}


def solve_translation(world: np.ndarray, px: np.ndarray, f: float, c: tuple[float, float]) -> np.ndarray:
    """Camera-frame offset t of the hand's metric landmarks (`world`, camera-aligned, origin at the hand)
    that projects them onto pixels `px` (pinhole, focal f, centre c): linear least squares, 2 rows a point."""
    du, dv = px[:, 0] - c[0], px[:, 1] - c[1]
    n = len(world)
    a = np.zeros((2 * n, 3))
    a[:n, 0], a[:n, 2] = f, -du
    a[n:, 1], a[n:, 2] = f, -dv
    b = np.concatenate([du * world[:, 2] - f * world[:, 0], dv * world[:, 2] - f * world[:, 1]])
    return np.linalg.lstsq(a, b, rcond=None)[0]


def _quat(m: np.ndarray) -> tuple[float, float, float, float]:
    """Rotation matrix -> (qx, qy, qz, qw)."""
    rv = cv2.Rodrigues(m)[0].ravel()
    ang = float(np.linalg.norm(rv))
    axis = rv / ang if ang > 1e-9 else np.zeros(3)
    s = np.sin(ang / 2)
    return float(axis[0] * s), float(axis[1] * s), float(axis[2] * s), float(np.cos(ang / 2))


def controller_pose(pts: np.ndarray) -> dict:
    """One hand (21 MediaPipe-ordered points, metres, in your frame -- Unity left-handed: x your right, y up,
    z your forward) as a Quest controller pose. The hand's frame is the controller's: z (forward) wrist ->
    middle knuckle, y (up) pinky -> index knuckle, x = y * z."""
    fwd = pts[MIDDLE_MCP] - pts[WRIST]
    fwd = fwd / np.linalg.norm(fwd)
    up = pts[INDEX_MCP] - pts[PINKY_MCP]
    up = up - (up @ fwd) * fwd
    up = up / np.linalg.norm(up)
    p = pts[WRIST]
    qx, qy, qz, qw = _quat(np.column_stack([np.cross(up, fwd), up, fwd]))
    return {"x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "qx": qx, "qy": qy, "qz": qz, "qw": qw}


def camera_to_operator(world: np.ndarray, t_cam: np.ndarray) -> np.ndarray:
    """Hand points in the camera frame (x right, y down, z away) -> your frame: the camera faces you, so -v."""
    return -(np.asarray(world, dtype=np.float64) + t_cam)


def pinch(world: np.ndarray) -> float:
    d = float(np.linalg.norm(world[THUMB_TIP] - world[INDEX_TIP]))
    return float(np.clip((PINCH_OPEN_M - d) / (PINCH_OPEN_M - PINCH_CLOSED_M), 0.0, 1.0))


def thumbs_up(pts: np.ndarray) -> bool:
    """Four fingers curled (tip nearer the wrist than 1.3 palm lengths) and the thumb out (its tip over 0.6 palm
    lengths from the index knuckle; in a plain fist it lies on the fingers)."""
    palm = np.linalg.norm(pts[MIDDLE_MCP] - pts[WRIST])
    curled = all(np.linalg.norm(pts[tip] - pts[WRIST]) < 1.3 * palm for tip in (8, 12, 16, 20))
    return curled and np.linalg.norm(pts[THUMB_TIP] - pts[INDEX_MCP]) > 0.6 * palm


class HoldGesture:
    """True once when the gesture has been held hold_s (by the frames' clock); again only after a release."""

    def __init__(self, hold_s: float = 1.0):
        self.hold_s, self.since, self.fired = hold_s, None, False

    def update(self, t: float, active: bool) -> bool:
        if not active:
            self.since, self.fired = None, False
            return False
        self.since = t if self.since is None else self.since
        if not self.fired and t - self.since >= self.hold_s:
            self.fired = True
            return True
        return False


def assign_sides(wrist_x: list[float]) -> list[str]:
    """Operator side per detected hand, from where its wrist is in the (unmirrored) image: your right hand is
    on the image's left. MediaPipe's own handedness label flickers, so it is not used."""
    if len(wrist_x) == 1:
        return ["right" if wrist_x[0] < 0.5 else "left"]
    order = np.argsort(wrist_x)
    sides = [""] * len(wrist_x)
    sides[order[0]], sides[order[-1]] = "right", "left"
    return sides


def build_packet(t: float, hands: dict, buttons: dict, rf: dict = _IDENTITY) -> dict:
    """hands: {"right" / "left": points[21, 3] in your frame (controller_pose)} for the tracked hands;
    rf: the reference (headset) pose, same frame."""
    msg = {"t": t, "v": 0, "rf": rf, "rg": 0.0, "lg": 0.0, "rigid": 1, **buttons}
    for side, c, valid, trig in (("right", "rc", "vr", "rt"), ("left", "lc", "vl", "lt")):
        if side in hands:
            msg[c], msg[valid], msg[trig] = controller_pose(hands[side]), 0, pinch(hands[side])
        else:
            msg[valid] = 2  # INVALID: that arm holds; re-anchored when the hand is back
    return msg


def _open_camera(path: str, width: int, height: int, fps: int) -> cv2.VideoCapture:
    m = re.fullmatch(r"/dev/video(\d+)", os.path.realpath(path))
    cap = cv2.VideoCapture(int(m.group(1)) if m else path, cv2.CAP_V4L2 if m else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {path}")
    return cap


def main() -> None:
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    here = os.path.dirname(os.path.abspath(__file__))
    default_model = os.path.join(here, "..", "..", "..", ".venv-handcam", "models", "hand_landmarker.task")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", default="/dev/video6")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5006)
    p.add_argument("--model", default=os.path.normpath(default_model))
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--video", help="replay a recorded video instead of the camera (real time; X pressed once both"
                   " hands are in view)")
    p.add_argument("--save", help="write the annotated (mirrored) view to this video file")
    args = p.parse_args()

    cap = cv2.VideoCapture(args.video) if args.video else _open_camera(args.camera, args.width, args.height, args.fps)
    writer = None
    landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=args.model), running_mode=vision.RunningMode.VIDEO, num_hands=2))
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    pending = {"x": bool(args.video), "y": False, "a": False, "b": False}
    last_ts = -1
    start_gesture = HoldGesture()
    t_start = time.monotonic()
    print(f"[hand_camera] {args.camera} -> UDP {args.host}:{args.port}. Keys in the preview: x y a b, q quit.", flush=True)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if args.video:
                    break
                raise SystemExit(f"camera {args.camera} stopped delivering frames")
            if args.video:  # play at the recorded pace
                time.sleep(max(0.0, t_start + cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - time.monotonic()))
            t = time.monotonic()
            h, w = frame.shape[:2]
            ts = max(int(t * 1000), last_ts + 1)  # VIDEO mode needs strictly increasing ms
            last_ts = ts
            res = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), ts)
            f = w / 2 / np.tan(np.radians(HFOV_DEG) / 2)
            hands, drawn = {}, []
            sides = assign_sides([lm[WRIST].x for lm in res.hand_landmarks]) if res.hand_landmarks else []
            for side, lm, wl in zip(sides, res.hand_landmarks, res.hand_world_landmarks):
                px = np.array([[q.x * w, q.y * h] for q in lm])
                world = np.array([[q.x, q.y, q.z] for q in wl])
                t_cam = solve_translation(world, px, f, (w / 2, h / 2))
                hands[side] = camera_to_operator(world, t_cam)
                drawn.append((side, px, t_cam[2]))

            if start_gesture.update(t, len(hands) == 2 and all(thumbs_up(p) for p in hands.values())):
                pending["x"] = True  # both thumbs up for 1 s = X
            # x waits for both hands (the teleop anchors only on two tracked controllers); the rest fire at once.
            buttons = {k: v and (k != "x" or len(hands) == 2) for k, v in pending.items()}
            for k, fired in buttons.items():
                if fired:
                    pending[k] = False
            # A press lasts this one packet; the next frame's is the release (the receiver keeps only the newest
            # packet, so a release sent right behind it could swallow the press).
            sock.sendto(json.dumps(build_packet(t, hands, buttons)).encode(), (args.host, args.port))
            if any(buttons.values()):
                print(f"[hand_camera] sent {', '.join(k.upper() for k, v in buttons.items() if v)}", flush=True)

            if args.no_preview and not args.save:
                continue
            view = cv2.flip(frame, 1)  # shown as a mirror: your right hand on the right
            for side, px, depth in drawn:
                for u, v in px:
                    cv2.circle(view, (int(w - u), int(v)), 3, (0, 255, 0), -1)
                u, v = px[WRIST]
                cv2.putText(view, f"{side[0].upper()} grip {pinch(hands[side]):.1f} z {depth:.2f}m",
                            (int(w - u) - 60, int(v) + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            status = "X armed: show BOTH hands" if pending["x"] else f"{len(hands)} hand(s)"
            cv2.putText(view, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            if args.save:
                if writer is None:
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
                writer.write(view)
            if args.no_preview:
                continue
            cv2.imshow("hand_camera", view)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if chr(key) in pending:
                pending[chr(key)] = True
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
