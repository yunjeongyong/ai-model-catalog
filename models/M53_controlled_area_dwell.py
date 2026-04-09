#!/usr/bin/env python3
"""
Restricted Area Prolonged Dwell Detector (M-53).

YOLO → person detection + ByteTrack tracking
ROI  → restricted zone polygon
Logic → person bottom-center inside ROI for N seconds → PROLONGED DWELL alert

Usage:
  python run_yolo_person_dwell_indicator.py \
    --video /path/to/video.mp4 \
    --polygon-json /path/to/roi.json \
    --dwell-sec 10 \
    --out-dir /path/to/output
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import List

import cv2
import numpy as np


PERSON_CLASS = 0

_FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
_FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def _put_pil_text(img, text, pos, font_size=16, color_bgr=(255, 255, 255), bold=True):
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.truetype(_FONT_BOLD if bold else _FONT_REG, font_size)
    except Exception:
        font = ImageFont.load_default()
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    draw.text(pos, text, font=font, fill=(color_bgr[2], color_bgr[1], color_bgr[0]))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def _load_polygon(json_path: str, *, frame_w: int, frame_h: int) -> List[np.ndarray]:
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    pts_list = []
    polys = data.get("polygons")
    if isinstance(polys, list) and polys:
        for poly in polys:
            if isinstance(poly, dict) and isinstance(poly.get("points"), list):
                pts = poly["points"]
                if len(pts) >= 3:
                    pts_list.append(pts)
    if not pts_list:
        raise ValueError(f"No valid polygon in {json_path}")
    img_size = data.get("image_size")
    src_w = int(img_size[0]) if isinstance(img_size, list) and len(img_size) == 2 else frame_w
    src_h = int(img_size[1]) if isinstance(img_size, list) and len(img_size) == 2 else frame_h
    contours = []
    for pts in pts_list:
        arr = np.array(
            [[float(p[0]) / src_w * frame_w, float(p[1]) / src_h * frame_h] for p in pts if len(p) >= 2],
            dtype=np.int32,
        )
        if len(arr) >= 3:
            contours.append(arr.reshape((-1, 1, 2)))
    return contours


def _build_roi_mask(contours, *, w: int, h: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if contours:
        cv2.fillPoly(mask, contours, 255)
    return mask


def _point_in_roi(mask: np.ndarray, x: int, y: int) -> bool:
    H, W = mask.shape[:2]
    x, y = max(0, min(W - 1, x)), max(0, min(H - 1, y))
    return bool(mask[y, x] > 0)


# ---------------------------------------------------------------------------
# GIF overlay
# ---------------------------------------------------------------------------

def _overlay_bgra(dst, src, x, y):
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

    def render(self, t_sec: float, size: int):
        if not self.frames:
            return None
        idx = int((t_sec * self.fps) % len(self.frames))
        return cv2.resize(self.frames[idx], (size, size), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Status card with dwell timer
# ---------------------------------------------------------------------------

def _draw_status_card(bgr, *, status, person_count, dwellers, max_dwell_sec, dwell_threshold):
    is_alarm = "SAFE" not in status.upper()
    accent = (255, 90, 90, 255) if is_alarm else (130, 220, 130, 255)

    try:
        from PIL import Image, ImageDraw, ImageFont
        h, w = bgr.shape[:2]
        scale = min(w, h) / 720.0
        scale = max(0.55, min(scale, 1.5))

        base = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        dejavu_b = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        dejavu = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        try:
            ft_title = ImageFont.truetype(dejavu_b, max(11, int(17 * scale)))
            ft_label = ImageFont.truetype(dejavu, max(9, int(13 * scale)))
            ft_value = ImageFont.truetype(dejavu_b, max(10, int(14 * scale)))
        except Exception:
            ft_title = ft_label = ft_value = ImageFont.load_default()

        cx, cy = int(10 * scale), int(10 * scale)
        cw = int(500 * scale)
        pad = int(10 * scale)
        row_h = int(18 * scale)

        rows = [
            ("Status", status.upper(), accent),
            ("Persons in Zone", str(dwellers), accent if dwellers > 0 else (200, 200, 200, 255)),
            ("Max Dwell", f"{max_dwell_sec:.1f}s / {dwell_threshold:.0f}s",
             accent if max_dwell_sec >= dwell_threshold else (200, 200, 200, 255)),
            ("Total Persons", str(person_count), (180, 220, 255, 255)),
        ]
        title_h = int(22 * scale)
        div_gap = int(6 * scale)
        ch_card = pad + title_h + div_gap * 2 + 2 + len(rows) * row_h + pad

        try:
            draw.rounded_rectangle((cx, cy, cx + cw, cy + ch_card), radius=int(7 * scale), fill=(20, 30, 35, 255))
        except Exception:
            draw.rectangle((cx, cy, cx + cw, cy + ch_card), fill=(20, 30, 35, 255))

        title = "DWELL TIME MONITOR"
        draw.text((cx + pad, cy + pad), title, font=ft_title, fill=(230, 230, 230, 255))

        div_y = cy + pad + title_h
        draw.line((cx + 8, div_y, cx + cw - 8, div_y), fill=(255, 255, 255, 120), width=1)

        ry = div_y + div_gap
        for label, val, color in rows:
            draw.text((cx + pad, ry), f"{label}:", font=ft_label, fill=(180, 180, 180, 255))
            bbox = draw.textbbox((0, 0), val, font=ft_value)
            vw = bbox[2] - bbox[0]
            draw.text((cx + cw - pad - vw, ry - 1), val, font=ft_value, fill=color)
            ry += row_h

        out = Image.alpha_composite(base, overlay).convert("RGB")
        return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
    except Exception:
        viz = bgr.copy()
        accent_bgr = (0, 0, 255) if is_alarm else (0, 200, 0)
        cv2.rectangle(viz, (10, 10), (310, 130), (20, 30, 35), -1)
        cv2.putText(viz, "DWELL TIME MONITOR", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
        cv2.putText(viz, f"Status: {status}", (20, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.4, accent_bgr, 1)
        return viz


# ---------------------------------------------------------------------------
# Dwell time bar above person bbox
# ---------------------------------------------------------------------------

def _draw_dwell_bar(viz, x1, y1, x2, dwell_sec, threshold):
    bar_w = x2 - x1
    bar_h = 8
    bar_y = max(0, y1 - 20)
    ratio = min(1.0, dwell_sec / threshold)

    cv2.rectangle(viz, (x1, bar_y), (x1 + bar_w, bar_y + bar_h), (60, 60, 60), -1)
    fill_w = int(bar_w * ratio)
    if ratio < 0.5:
        bar_color = (0, 200, 100)
    elif ratio < 1.0:
        bar_color = (0, 180, 255)
    else:
        bar_color = (0, 0, 255)
    cv2.rectangle(viz, (x1, bar_y), (x1 + fill_w, bar_y + bar_h), bar_color, -1)


# ---------------------------------------------------------------------------
# Re-encode
# ---------------------------------------------------------------------------

def _reencode_h264(src: Path, fps: float):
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
    ap = argparse.ArgumentParser(description="Person Restricted Area Dwell Detector (M-53)")
    ap.add_argument("--video", required=True)
    ap.add_argument("--polygon-json", required=True)
    ap.add_argument("--out-dir", default="/raid/DATA/yyj/yyj/aimodels/output")
    ap.add_argument("--out-name", default="")

    ap.add_argument("--yolo-weights", default="/raid/DATA/yyj/yyj/aimodels/models/yolov12l.pt")
    ap.add_argument("--yolo-conf", type=float, default=0.30)
    ap.add_argument("--yolo-imgsz", type=int, default=1280)

    ap.add_argument("--safe-gif", default="/raid/DATA/yyj/yyj/aimodels/data/animation/Green Security Camera.gif")
    ap.add_argument("--alarm-gif", default="/raid/DATA/yyj/yyj/aimodels/data/animation/Sos animation.gif")
    ap.add_argument("--gif-size", type=int, default=100)
    ap.add_argument("--gif-margin", type=int, default=12)

    ap.add_argument("--dwell-sec", type=float, default=10.0,
                    help="Seconds inside ROI before triggering dwell alert")
    ap.add_argument("--alarm-hold-sec", type=float, default=3.0)
    ap.add_argument("--polygon-alpha", type=float, default=0.10,
                    help="ROI polygon overlay transparency")

    args = ap.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = args.out_name or f"dwell_M53_{video_path.stem}.mp4"
    out_path = out_dir / out_name

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    contours_roi = _load_polygon(str(args.polygon_json), frame_w=W, frame_h=H)
    roi_mask = _build_roi_mask(contours_roi, w=W, h=H)

    from ultralytics import YOLO
    yolo = YOLO(args.yolo_weights)
    print(f"[YOLO] Loaded {args.yolo_weights}")

    safe_gif = GifIndicator(args.safe_gif)
    alarm_gif = GifIndicator(args.alarm_gif)

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    # per-track: cumulative seconds inside ROI
    track_dwell_frames: dict[int, int] = defaultdict(int)
    track_alerted: set[int] = set()
    alarm_on = False
    last_alarm_sec = -1e9
    frame_idx = 0

    dwell_frames_threshold = int(args.dwell_sec * fps)

    print(f"[INFO] Video: {video_path.name} ({W}x{H} @ {fps:.1f}fps, {total_frames} frames)")
    print(f"[INFO] ROI polygons: {len(contours_roi)}")
    print(f"[INFO] Dwell threshold: {args.dwell_sec}s ({dwell_frames_threshold} frames)")
    print(f"[INFO] Output: {out_path}")

    t_start = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t_sec = frame_idx / max(fps, 1e-6)

            results = yolo.track(frame, persist=True, tracker="bytetrack.yaml",
                                 classes=[PERSON_CLASS],
                                 conf=args.yolo_conf, imgsz=args.yolo_imgsz, verbose=False)

            persons = []
            for r in results:
                if r.boxes is None or r.boxes.id is None:
                    continue
                for i, box in enumerate(r.boxes):
                    conf = float(box.conf[0])
                    track_id = int(r.boxes.id[i])
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    persons.append((x1, y1, x2, y2, conf, track_id))

            active_ids = set()
            current_dwellers = []
            max_dwell_sec = 0.0

            for x1, y1, x2, y2, conf, tid in persons:
                active_ids.add(tid)
                bcx = (x1 + x2) // 2
                bcy = y2
                inside = _point_in_roi(roi_mask, bcx, bcy)

                if inside:
                    track_dwell_frames[tid] += 1
                else:
                    track_dwell_frames[tid] = max(0, track_dwell_frames[tid] - 2)

                dwell_s = track_dwell_frames[tid] / fps
                max_dwell_sec = max(max_dwell_sec, dwell_s)

                if track_dwell_frames[tid] >= dwell_frames_threshold:
                    current_dwellers.append((x1, y1, x2, y2, conf, tid))
                    if tid not in track_alerted:
                        track_alerted.add(tid)
                        print(f"[ALERT] t={t_sec:.2f}s | Track {tid} dwell {dwell_s:.1f}s exceeded threshold")

            stale = [k for k in track_dwell_frames if k not in active_ids]
            for k in stale:
                del track_dwell_frames[k]

            if current_dwellers:
                alarm_on = True
                last_alarm_sec = t_sec
            elif alarm_on and (t_sec - last_alarm_sec) > args.alarm_hold_sec:
                alarm_on = False

            # --- Visualization ---
            frame[:50, :750] = 0  # erase timestamp from source
            viz = frame.copy()

            if args.polygon_alpha > 0:
                roi_overlay = viz.copy()
                roi_color = (0, 80, 255) if alarm_on else (0, 180, 255)
                for c in contours_roi:
                    cv2.fillPoly(roi_overlay, [c], roi_color)
                for c in contours_roi:
                    cv2.polylines(roi_overlay, [c], True, (255, 255, 255), 2, cv2.LINE_AA)
                pa = float(np.clip(args.polygon_alpha, 0.0, 1.0))
                cv2.addWeighted(roi_overlay, pa, viz, 1.0 - pa, 0.0, dst=viz)

            if alarm_on:
                red_layer = np.zeros_like(viz)
                red_layer[:] = (0, 0, 255)
                viz = cv2.addWeighted(red_layer, 0.25, viz, 0.75, 0)

            dweller_ids = set(tid for _, _, _, _, _, tid in current_dwellers)
            dweller_ids |= (track_alerted & active_ids)

            # Only draw bbox for the largest person (by area)
            largest_tid = None
            largest_area = 0
            for x1, y1, x2, y2, conf, tid in persons:
                area = (x2 - x1) * (y2 - y1)
                if area > largest_area:
                    largest_area = area
                    largest_tid = tid

            for x1, y1, x2, y2, conf, tid in persons:
                if tid != largest_tid:
                    continue

                is_dweller = tid in dweller_ids
                inside = _point_in_roi(roi_mask, (x1 + x2) // 2, y2)
                dwell_s = track_dwell_frames.get(tid, 0) / fps

                if is_dweller:
                    color = (0, 0, 255)
                elif inside:
                    color = (0, 180, 255)
                else:
                    color = (0, 255, 0)

                cv2.rectangle(viz, (x1, y1), (x2, y2), color, 2)

                bcx, bcy = (x1 + x2) // 2, y2
                cv2.circle(viz, (bcx, bcy), 5, color, -1)

                if inside and dwell_s > 0:
                    _draw_dwell_bar(viz, x1, y1, x2, dwell_s, args.dwell_sec)

            status_txt = "PROLONGED DWELL" if alarm_on else "SAFE"
            viz = _draw_status_card(
                viz,
                status=status_txt,
                person_count=len(persons),
                dwellers=len([tid for tid in dweller_ids if tid in active_ids]),
                max_dwell_sec=max_dwell_sec,
                dwell_threshold=args.dwell_sec,
            )

            gif = (alarm_gif if alarm_on else safe_gif).render(t_sec, args.gif_size)
            if gif is not None:
                _overlay_bgra(viz, gif, args.gif_margin, H - args.gif_size - args.gif_margin)

            writer.write(viz)
            frame_idx += 1

    finally:
        cap.release()
        writer.release()

    elapsed = time.time() - t_start
    _reencode_h264(out_path, fps)
    print(f"\n[DONE] {out_path}  ({frame_idx} frames, {elapsed:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
