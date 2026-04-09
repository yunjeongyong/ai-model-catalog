#!/usr/bin/env python3
"""
RF-DETR person safety (update engine) with GIF indicator - restored.

This script runs the updated RF-DETR engine and overlays:
- safe gif when no person is detected
- alarm gif when any person is detected

Note: The underlying RF-DETR standalone detector in video_pose_detection.py currently
post-processes only the "person" class. This restored script focuses on person presence.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

DEFAULT_ENGINE = "/workspace/XIITotalEngine/engines/rfdetr_person_safety_update.engine"
DEFAULT_VIDEO = "/root/xaiva/video/E01_001.mp4"

DEFAULT_SAFE_GIF = "/workspace/video/animation/Green Security Camera.gif"
DEFAULT_ALARM_GIF = "/workspace/video/animation/Sos animation.gif"


def _maybe_remap_root_xaiva_to_workspace(p: str) -> str:
    if p.startswith("/root/xaiva/"):
        return "/workspace/" + p[len("/root/xaiva/") :]
    if p.startswith("/xaiva/"):
        return "/workspace/" + p[len("/xaiva/") :]
    return p


def _overlay_bgra(dst_bgr: np.ndarray, src_bgra: np.ndarray, x: int, y: int) -> None:
    if src_bgra is None or src_bgra.ndim != 3 or src_bgra.shape[2] != 4:
        return
    H, W = dst_bgr.shape[:2]
    h, w = src_bgra.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(W, x + w), min(H, y + h)
    if x1 >= x2 or y1 >= y2:
        return
    roi = dst_bgr[y1:y2, x1:x2]
    src = src_bgra[(y1 - y) : (y2 - y), (x1 - x) : (x2 - x)]
    alpha = src[:, :, 3:4].astype(np.float32) / 255.0
    roi[:] = ((1.0 - alpha) * roi.astype(np.float32) + alpha * src[:, :, :3].astype(np.float32)).astype(np.uint8)


class GifIndicator:
    def __init__(self, gif_path: str, fps: float = 25.0):
        from PIL import Image, ImageSequence

        self.gif_path = Path(_maybe_remap_root_xaiva_to_workspace(gif_path))
        if not self.gif_path.exists():
            raise FileNotFoundError(self.gif_path)
        self.fps = float(fps)
        frames: list[np.ndarray] = []
        with Image.open(self.gif_path) as im:
            for f in ImageSequence.Iterator(im):
                rgba = np.array(f.convert("RGBA"))
                frames.append(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
        if not frames:
            raise RuntimeError(f"Failed to read gif frames: {self.gif_path}")
        self.frames = frames

    def render(self, t_seconds: float, size: int) -> np.ndarray:
        idx = int((t_seconds * self.fps) % len(self.frames))
        return cv2.resize(self.frames[idx], (int(size), int(size)), interpolation=cv2.INTER_AREA)


def _import_rfdetr_detector():
    sys.path.insert(0, "/workspace/XIITotalEngine/samples/rfdetr_rtmpose_integration")
    from video_pose_detection import RFDETRDetector  # type: ignore

    return RFDETRDetector


def main() -> int:
    ap = argparse.ArgumentParser(description="RF-DETR person safety update with indicator (restored)")
    ap.add_argument("--engine", type=str, default=DEFAULT_ENGINE)
    ap.add_argument("--video", type=str, default=DEFAULT_VIDEO)
    ap.add_argument("--output-dir", type=str, default="")

    ap.add_argument("--safe-gif", type=str, default=DEFAULT_SAFE_GIF)
    ap.add_argument("--alarm-gif", type=str, default=DEFAULT_ALARM_GIF)
    ap.add_argument("--gif-size", type=int, default=240)
    ap.add_argument("--gif-margin", type=int, default=15)
    ap.add_argument("--gif-fps", type=float, default=25.0)
    ap.add_argument("--alarm-hold-seconds", type=float, default=5.0)
    ap.add_argument("--draw-boxes", action="store_true")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    engine = Path(_maybe_remap_root_xaiva_to_workspace(args.engine))
    video = Path(_maybe_remap_root_xaiva_to_workspace(args.video))
    if not engine.exists():
        raise FileNotFoundError(engine)
    if not video.exists():
        raise FileNotFoundError(video)

    out_dir = Path(_maybe_remap_root_xaiva_to_workspace(args.output_dir)) if args.output_dir else None
    if out_dir is None:
        out_dir = Path("/workspace/output") / f"safety_update_{video.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "output_video.mp4"

    RFDETRDetector = _import_rfdetr_detector()
    det = RFDETRDetector(str(engine))

    safe_gif = GifIndicator(args.safe_gif, fps=float(args.gif_fps))
    alarm_gif = GifIndicator(args.alarm_gif, fps=float(args.gif_fps))

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    last_alarm_t = -1e9
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            t_sec = float(frame_idx) / float(fps if fps > 1e-6 else 30.0)

            persons = det.detect(frame)
            alarm_now = len(persons) > 0
            if alarm_now:
                last_alarm_t = t_sec
                if args.debug:
                    print(f"[ALARM] t={t_sec:.2f} persons={len(persons)}", flush=True)

            alarm_on = (t_sec - last_alarm_t) <= float(args.alarm_hold_seconds) and last_alarm_t > -1e8

            viz = frame.copy()
            if args.draw_boxes:
                for p in persons:
                    x1, y1, x2, y2 = map(int, p["bbox"])
                    cv2.rectangle(viz, (x1, y1), (x2, y2), (0, 0, 255) if alarm_on else (0, 255, 0), 2)

            icon = (alarm_gif if alarm_on else safe_gif).render(t_seconds=t_sec, size=int(args.gif_size))
            _overlay_bgra(viz, icon, int(args.gif_margin), int(H - int(args.gif_size) - int(args.gif_margin)))

            writer.write(viz)
            frame_idx += 1

    finally:
        cap.release()
        writer.release()

    print(f"[OK] Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


