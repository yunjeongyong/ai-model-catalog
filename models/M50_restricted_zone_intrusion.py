#!/usr/bin/env python3
"""
Restricted Area Intrusion Detector (M-20) — v4
  YOLO person detection + Optical Flow ROI tracking (no SAM3).

Pipeline:
  1) Optical Flow  → 카메라 이동 추정, ROI 폴리곤을 매 프레임 변환
  2) YOLO v12l     → 사람 검출
  3) Intrusion     → 사람 bbox 하단이 ROI 내부인지 판별
  4) SOS Event     → 침입 시 빨간 오버레이 + SOS gif (밖이면 즉시 해제)

Usage:
  python3 restricted_M20_v4_code.py --video /path/to/video.mp4
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

_FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
_FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

HARDCODED_ROI = [
    (711, 147), (895, 156), (935, 546), (563, 527),
]

PERSON_CLASS = 0


def _put_pil_text(img, text, pos, font_size=16, color_bgr=(255, 255, 255), bold=True):
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype(_FONT_BOLD if bold else _FONT_REG, font_size)
    except Exception:
        font = ImageFont.load_default()
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    draw.text(pos, text, font=font, fill=(color_bgr[2], color_bgr[1], color_bgr[0]))
    result = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    np.copyto(img, result)
    return img


# ---------------------------------------------------------------------------
# ROI helpers
# ---------------------------------------------------------------------------

def _build_roi_mask(contours: List[np.ndarray], *, w: int, h: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if contours:
        cv2.fillPoly(mask, contours, 255)
    return mask


def _any_foot_in_roi(mask: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> bool:
    H, W = mask.shape[:2]
    cx = max(0, min(W - 1, (x1 + x2) // 2))
    cy = max(0, min(H - 1, (y1 + y2) // 2))
    foot_y = min(H - 1, y2)
    foot_lx = max(0, min(W - 1, x1 + (x2 - x1) // 4))
    foot_rx = max(0, min(W - 1, x2 - (x2 - x1) // 4))
    lower_y = max(0, min(H - 1, y1 + (y2 - y1) * 3 // 4))
    return bool(
        mask[cy, cx] > 0
        or mask[lower_y, cx] > 0
        or mask[foot_y, cx] > 0
        or mask[foot_y, foot_lx] > 0
        or mask[foot_y, foot_rx] > 0
    )


def _clamp_roi(pts: np.ndarray, w: int, h: int) -> np.ndarray:
    pts[:, :, 0] = np.clip(pts[:, :, 0], 0, w - 1)
    pts[:, :, 1] = np.clip(pts[:, :, 1], 0, h - 1)
    return pts


# ---------------------------------------------------------------------------
# Optical flow camera motion estimator
# ---------------------------------------------------------------------------

class CameraMotionTracker:
    def __init__(self):
        self.prev_gray = None
        self.feature_params = dict(maxCorners=300, qualityLevel=0.01,
                                   minDistance=10, blockSize=7)
        self.lk_params = dict(winSize=(21, 21), maxLevel=3,
                              criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

    def update(self, frame: np.ndarray) -> np.ndarray | None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is None:
            self.prev_gray = gray
            return None
        pts0 = cv2.goodFeaturesToTrack(self.prev_gray, **self.feature_params)
        if pts0 is None or len(pts0) < 10:
            self.prev_gray = gray
            return None
        pts1, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, pts0, None, **self.lk_params)
        good0 = pts0[status.flatten() == 1]
        good1 = pts1[status.flatten() == 1]
        if len(good0) < 6:
            self.prev_gray = gray
            return None
        M, _ = cv2.estimateAffinePartial2D(good0, good1, method=cv2.RANSAC, ransacReprojThreshold=3.0)
        self.prev_gray = gray
        return M


def _transform_roi(roi_pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    pts_f = roi_pts.astype(np.float64).reshape(-1, 2)
    ones = np.ones((pts_f.shape[0], 1), dtype=np.float64)
    pts_h = np.hstack([pts_f, ones])
    out = (M @ pts_h.T).T
    return out.reshape(-1, 1, 2).astype(np.int32)


# ---------------------------------------------------------------------------
# GIF overlay
# ---------------------------------------------------------------------------

def _overlay_bgra(dst: np.ndarray, src: np.ndarray, x: int, y: int) -> None:
    if src is None or src.ndim != 3 or src.shape[2] != 4:
        return
    H, W = dst.shape[:2]
    h, w = src.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(W, x + w), min(H, y + h)
    if x1 >= x2 or y1 >= y2:
        return
    roi = dst[y1:y2, x1:x2]
    crop = src[(y1 - y):(y2 - y), (x1 - x):(x2 - x)]
    alpha = crop[:, :, 3:4].astype(np.float32) / 255.0
    roi[:] = ((1.0 - alpha) * roi.astype(np.float32) + alpha * crop[:, :, :3].astype(np.float32)).astype(np.uint8)


class GifIndicator:
    def __init__(self, gif_path: str, fps: float = 25.0):
        from PIL import Image, ImageSequence
        self.fps = fps
        self.frames: list[np.ndarray] = []
        p = Path(gif_path)
        if not p.exists():
            return
        with Image.open(p) as im:
            for f in ImageSequence.Iterator(im):
                rgba = np.array(f.convert("RGBA"))
                self.frames.append(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))

    def render(self, t_sec: float, size: int) -> np.ndarray | None:
        if not self.frames:
            return None
        idx = int((t_sec * self.fps) % len(self.frames))
        return cv2.resize(self.frames[idx], (size, size), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Status bar
# ---------------------------------------------------------------------------

def _draw_status_card(
    bgr: np.ndarray,
    *,
    status: str,
    intrusion_count: int,
) -> np.ndarray:
    is_alarm = status.upper() != "SAFE"
    accent = (255, 90, 90, 255) if is_alarm else (130, 220, 130, 255)
    try:
        from PIL import Image, ImageDraw, ImageFont
        h, w = bgr.shape[:2]
        base = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        dejavu_b = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        dejavu = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        ft_title = ImageFont.truetype(dejavu_b, 20)
        ft_label = ImageFont.truetype(dejavu, 15)
        ft_value = ImageFont.truetype(dejavu_b, 17)
        cx, cy = 16, 16
        cw = 360
        pad = 14
        rows = [
            ("Status", status.upper(), accent),
            ("Intrusion", f"{intrusion_count} person(s)", (255, 80, 80, 255) if intrusion_count > 0 else (200, 200, 200, 255)),
        ]
        ch_card = pad + 26 + 6 + len(rows) * 22 + pad
        try:
            draw.rounded_rectangle((cx, cy, cx + cw, cy + ch_card), radius=10, fill=(20, 30, 35, 180))
        except Exception:
            draw.rectangle((cx, cy, cx + cw, cy + ch_card), fill=(20, 30, 35, 180))
        draw.text((cx + pad, cy + pad), "RESTRICTED AREA MONITOR", font=ft_title, fill=(230, 230, 230, 255))
        div_y = cy + pad + 26
        draw.line((cx + 12, div_y, cx + cw - 12, div_y), fill=(255, 255, 255, 120), width=1)
        ry = div_y + 7
        for label, val, color in rows:
            draw.text((cx + pad, ry), f"{label}:", font=ft_label, fill=(180, 180, 180, 255))
            bbox_t = draw.textbbox((0, 0), val, font=ft_value)
            vw = bbox_t[2] - bbox_t[0]
            draw.text((cx + cw - pad - vw, ry - 1), val, font=ft_value, fill=color)
            ry += 22
        out = Image.alpha_composite(base, overlay).convert("RGB")
        return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
    except Exception:
        cv2.rectangle(bgr, (14, 14), (370, 160), (20, 30, 35), -1)
        _put_pil_text(bgr, "RESTRICTED AREA MONITOR", (28, 22), font_size=14, color_bgr=(230, 230, 230), bold=True)
        return bgr


# ---------------------------------------------------------------------------
# Re-encode
# ---------------------------------------------------------------------------

def _reencode_h264(src: Path, fps: float) -> None:
    tmp = src.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(src),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-r", str(fps), "-vsync", "cfr",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(tmp),
    ]
    try:
        subprocess.run(cmd, check=True)
        tmp.replace(src)
        print(f"[OK] Re-encoded H.264: {src}")
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"[WARN] ffmpeg re-encode failed ({e})")
        if tmp.exists():
            tmp.unlink()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Restricted area intrusion (M-20) — v4 YOLO + Optical Flow ROI")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out-dir", default="/raid/DATA/yyj/yyj/aimodels/output")
    ap.add_argument("--out-name", default="")

    ap.add_argument("--yolo-model", default="/raid/DATA/yyj/yyj/aimodels/models/yolov12l.pt")
    ap.add_argument("--yolo-conf", type=float, default=0.50)
    ap.add_argument("--yolo-imgsz", type=int, default=1280)

    ap.add_argument("--safe-gif", default="/raid/DATA/yyj/yyj/aimodels/data/animation/Green Security Camera.gif")
    ap.add_argument("--alarm-gif", default="/raid/DATA/yyj/yyj/aimodels/data/animation/Sos animation.gif")
    ap.add_argument("--gif-size", type=int, default=120)
    ap.add_argument("--gif-margin", type=int, default=10)

    ap.add_argument("--static-until-sec", type=float, default=8.0)
    ap.add_argument("--static-after-sec", type=float, default=10.0)
    ap.add_argument("--roi-alpha", type=float, default=0.22)
    ap.add_argument("--red-overlay-alpha", type=float, default=0.35)
    ap.add_argument("--alarm-hold-sec", type=float, default=1.0)
    args = ap.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = args.out_name or f"restricted_M20_{video_path.stem}.mp4"
    out_path = out_dir / out_name

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Initial ROI polygon
    cur_roi_pts = np.array(HARDCODED_ROI, dtype=np.int32).reshape((-1, 1, 2))
    print(f"[INFO] Initial ROI: {HARDCODED_ROI}")

    cam_tracker = CameraMotionTracker()

    # YOLO
    from ultralytics import YOLO
    yolo = YOLO(str(args.yolo_model))
    print(f"[YOLO] Loaded {args.yolo_model}")

    safe_gif = GifIndicator(args.safe_gif, fps)
    alarm_gif = GifIndicator(args.alarm_gif, fps)

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    alarm_latched = False
    last_alarm_sec = -1e9
    frame_idx = 0

    print(f"[INFO] Video: {video_path.name} ({W}x{H} @ {fps:.1f}fps, {total_frames} frames)")
    print(f"[INFO] Output: {out_path}")

    t_start = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t_sec = frame_idx / max(fps, 1e-6)

            # --- Optical flow: shift ROI only during tracking window ---
            M = cam_tracker.update(frame)
            if M is not None and args.static_until_sec < t_sec <= args.static_after_sec:
                cur_roi_pts = _transform_roi(cur_roi_pts, M)
                cur_roi_pts = _clamp_roi(cur_roi_pts, W, H)

            cur_contours = [cur_roi_pts]
            cur_roi_mask = _build_roi_mask(cur_contours, w=W, h=H)

            # --- YOLO person detection ---
            results = yolo.predict(frame, imgsz=args.yolo_imgsz, conf=args.yolo_conf,
                                   classes=[PERSON_CLASS], verbose=False)

            persons: list[Tuple[int, int, int, int, float]] = []
            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
                confs = boxes.conf.cpu().numpy().astype(np.float32)
                for i in range(len(xyxy)):
                    x1, y1, x2, y2 = int(xyxy[i][0]), int(xyxy[i][1]), int(xyxy[i][2]), int(xyxy[i][3])
                    persons.append((x1, y1, x2, y2, float(confs[i])))

            persons_in = []
            persons_out = []
            for det in persons:
                x1, y1, x2, y2, sc = det
                if t_sec < 13.0 and _any_foot_in_roi(cur_roi_mask, x1, y1, x2, y2):
                    persons_in.append(det)
                else:
                    persons_out.append(det)

            intrusion_count = len(persons_in)
            currently_intruding = intrusion_count > 0

            alarm_on = currently_intruding and t_sec < 13.0

            # --- Visualize ---
            viz = frame.copy()

            # ROI polygon overlay — v1 style
            roi_bgr = (255, 0, 0)  # pure blue BGR (same as M51)
            alarm_roi_bgr = (0, 0, 255)  # red
            fill_color = alarm_roi_bgr if alarm_on else roi_bgr

            roi_overlay = viz.copy()
            cv2.fillPoly(roi_overlay, cur_contours, fill_color)
            alpha = float(np.clip(args.roi_alpha, 0.0, 1.0))
            viz = cv2.addWeighted(viz, 1 - alpha, roi_overlay, alpha, 0)

            # Person bboxes
            lbl_scale = min(W, H) / 720.0
            fs = max(10, int(13 * lbl_scale))

            for x1, y1, x2, y2, sc in persons_in:
                cv2.rectangle(viz, (x1, y1), (x2, y2), (0, 0, 255), 2)
                _put_pil_text(viz, "INTRUSION", (x1, max(0, y1 - fs - 4)),
                              font_size=fs, color_bgr=(0, 0, 255), bold=True)

            for x1, y1, x2, y2, sc in persons_out:
                cv2.rectangle(viz, (x1, y1), (x2, y2), (0, 255, 0), 2)
                _put_pil_text(viz, "Person", (x1, max(0, y1 - fs - 4)),
                              font_size=fs, color_bgr=(0, 255, 0), bold=True)

            # Full-screen red overlay on SOS
            if alarm_on:
                red_layer = np.full_like(viz, (0, 0, 255), dtype=np.uint8)
                viz = cv2.addWeighted(viz, 1 - args.red_overlay_alpha, red_layer, args.red_overlay_alpha, 0)

            status_txt = "SOS - INTRUSION" if alarm_on else "SAFE"
            viz = _draw_status_card(
                viz,
                status=status_txt,
                intrusion_count=intrusion_count,
            )

            gif = (alarm_gif if alarm_on else safe_gif).render(t_sec, args.gif_size)
            if gif is not None:
                _overlay_bgra(viz, gif, args.gif_margin, H - args.gif_size - args.gif_margin)

            writer.write(viz)
            frame_idx += 1

            if frame_idx % 48 == 0:
                print(f"  f{frame_idx} t={t_sec:.1f}s  persons={len(persons)} in_roi={intrusion_count} alarm={alarm_on}")

    finally:
        cap.release()
        writer.release()

    elapsed = time.time() - t_start
    _reencode_h264(out_path, fps)
    print(f"\n[DONE] {out_path}  ({frame_idx} frames, {elapsed:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
