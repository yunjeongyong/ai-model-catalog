#!/usr/bin/env python3
"""
Vehicle Restricted Lane Intrusion Detector (M-21).

YOLO → vehicle detection (car/truck/motorcycle) + ByteTrack tracking
ROI  → restricted lane polygon
Logic → vehicle bottom-center inside ROI for N frames → ILLEGAL ENTRY

Bus class is EXEMPT (bus-only lane).

Usage:
  python run_yolo_vehicle_lane_intrusion.py \
    --video /path/to/traffic.mp4 \
    --polygon-json /path/to/roi.json \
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


VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
EXEMPT_CLASSES = {5}  # bus is allowed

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


# ---------------------------------------------------------------------------
# ROI helpers
# ---------------------------------------------------------------------------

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
        pts = data.get("points_used")
        if isinstance(pts, list) and len(pts) >= 3:
            pts_list = [pts]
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
    x = max(0, min(W - 1, x))
    y = max(0, min(H - 1, y))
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
# Status card
# ---------------------------------------------------------------------------

def _draw_status_card(bgr, *, status, vehicle_count, intruder_count, total_entries, card_y=14):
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

        cx, cy = int(10 * scale), card_y
        cw = int(280 * scale)
        pad = int(10 * scale)
        row_h = int(18 * scale)

        rows = [
            ("Status", status.upper(), accent),
            ("Vehicles", str(vehicle_count), (180, 220, 255, 255)),
            ("Intruders", str(intruder_count), accent if intruder_count > 0 else (200, 200, 200, 255)),
            ("Total Entries", str(total_entries), (255, 180, 100, 255) if total_entries > 0 else (200, 200, 200, 255)),
        ]
        title_h = int(22 * scale)
        div_gap = int(6 * scale)
        ch_card = pad + title_h + div_gap * 2 + 2 + len(rows) * row_h + pad

        try:
            draw.rounded_rectangle((cx, cy, cx + cw, cy + ch_card), radius=int(7 * scale), fill=(20, 30, 35, 180))
        except Exception:
            draw.rectangle((cx, cy, cx + cw, cy + ch_card), fill=(20, 30, 35, 180))

        title = "RESTRICTED LANE MONITOR"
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
        cv2.rectangle(viz, (10, 10), (300, 130), (20, 30, 35), -1)
        cv2.putText(viz, "RESTRICTED LANE MONITOR", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
        cv2.putText(viz, f"Status: {status}", (20, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.4, accent_bgr, 1)
        cv2.putText(viz, f"Vehicles: {vehicle_count}  Intruders: {intruder_count}", (20, 76),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
        return viz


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
    ap = argparse.ArgumentParser(description="Vehicle Restricted Lane Intrusion (M-21)")
    ap.add_argument("--video", required=True)
    ap.add_argument("--polygon-json", required=True)
    ap.add_argument("--out-dir", default="/raid/DATA/yyj/yyj/aimodels/output")
    ap.add_argument("--out-name", default="")

    ap.add_argument("--yolo-weights", default="/raid/DATA/yyj/yyj/aimodels/models/yolov12l.pt")
    ap.add_argument("--yolo-conf", type=float, default=0.30)
    ap.add_argument("--yolo-imgsz", type=int, default=1280)

    ap.add_argument("--safe-gif", default="/raid/DATA/yyj/yyj/aimodels/data/animation/Green Security Camera.gif")
    ap.add_argument("--alarm-gif", default="/raid/DATA/yyj/yyj/aimodels/data/animation/Sos animation.gif")
    ap.add_argument("--gif-size", type=int, default=110)
    ap.add_argument("--gif-margin", type=int, default=12)

    ap.add_argument("--hold-frames", type=int, default=5,
                    help="Frames inside ROI before triggering alert")
    ap.add_argument("--polygon-alpha", type=float, default=0.15)
    ap.add_argument("--red-overlay-alpha", type=float, default=0.0)
    ap.add_argument("--alarm-hold-sec", type=float, default=2.0)
    ap.add_argument("--min-box-area", type=int, default=0,
                    help="Skip bboxes smaller than this area (pixels)")
    ap.add_argument("--card-y", type=int, default=14,
                    help="Status card Y position (top-left corner)")

    args = ap.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = args.out_name or f"lane_M21_{video_path.stem}.mp4"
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

    # per-track state: how many consecutive frames inside ROI
    track_inside_count: dict[int, int] = defaultdict(int)
    track_alerted: set[int] = set()
    total_entries = 0
    alarm_on = False
    last_alarm_sec = -1e9
    frame_idx = 0

    print(f"[INFO] Video: {video_path.name} ({W}x{H} @ {fps:.1f}fps, {total_frames} frames)")
    print(f"[INFO] ROI polygons: {len(contours_roi)}")
    print(f"[INFO] Hold frames: {args.hold_frames}")
    print(f"[INFO] Output: {out_path}")

    t_start = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t_sec = frame_idx / max(fps, 1e-6)

            results = yolo.track(frame, persist=True, tracker="bytetrack.yaml",
                                 conf=args.yolo_conf, imgsz=args.yolo_imgsz, verbose=False)

            vehicles = []
            for r in results:
                if r.boxes is None or r.boxes.id is None:
                    continue
                for i, box in enumerate(r.boxes):
                    cls_id = int(box.cls[0])
                    if cls_id not in VEHICLE_CLASSES:
                        continue
                    conf = float(box.conf[0])
                    track_id = int(r.boxes.id[i])
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    if args.min_box_area > 0 and (x2 - x1) * (y2 - y1) < args.min_box_area:
                        continue
                    vehicles.append((x1, y1, x2, y2, conf, track_id, cls_id))

            current_intruders = []
            active_ids = set()

            for x1, y1, x2, y2, conf, tid, cls_id in vehicles:
                active_ids.add(tid)
                if cls_id in EXEMPT_CLASSES:
                    track_inside_count[tid] = 0
                    continue

                bcx = (x1 + x2) // 2
                bcy = y2
                inside = _point_in_roi(roi_mask, bcx, bcy)

                if inside:
                    track_inside_count[tid] += 1
                else:
                    track_inside_count[tid] = max(0, track_inside_count[tid] - 2)

                if track_inside_count[tid] >= args.hold_frames:
                    current_intruders.append((x1, y1, x2, y2, conf, tid, cls_id))
                    if tid not in track_alerted:
                        track_alerted.add(tid)
                        total_entries += 1
                        cls_name = VEHICLE_CLASSES.get(cls_id, "vehicle")
                        print(f"[ALERT] t={t_sec:.2f}s | Track {tid} ({cls_name}) entered restricted lane")

            stale = [k for k in track_inside_count if k not in active_ids]
            for k in stale:
                del track_inside_count[k]

            if current_intruders:
                alarm_on = True
                last_alarm_sec = t_sec
            elif alarm_on and (t_sec - last_alarm_sec) > args.alarm_hold_sec:
                alarm_on = False

            # --- Visualization ---
            viz = frame.copy()

            if alarm_on and args.red_overlay_alpha > 0:
                red_layer = np.zeros_like(viz)
                red_layer[:] = (0, 0, 255)
                viz = cv2.addWeighted(red_layer, args.red_overlay_alpha, viz, 1.0 - args.red_overlay_alpha, 0)

            # Once a vehicle is flagged, it stays red for as long as it's tracked
            intruder_ids = set(tid for _, _, _, _, _, tid, _ in current_intruders)
            intruder_ids |= (track_alerted & active_ids)

            visible_intruder_count = 0
            for x1, y1, x2, y2, conf, tid, cls_id in vehicles:
                cls_name = VEHICLE_CLASSES.get(cls_id, "?")
                is_exempt = cls_id in EXEMPT_CLASSES
                is_intruder = tid in intruder_ids

                if is_intruder:
                    visible_intruder_count += 1

                if is_exempt:
                    color = (255, 200, 0)
                elif is_intruder:
                    color = (0, 0, 255)
                else:
                    color = (0, 255, 0)

                cv2.rectangle(viz, (x1, y1), (x2, y2), color, 2)

                bcx, bcy = (x1 + x2) // 2, y2
                cv2.circle(viz, (bcx, bcy), 4, color, -1)

            status_txt = "ILLEGAL LANE ENTRY" if alarm_on else "SAFE"
            viz = _draw_status_card(
                viz,
                status=status_txt,
                vehicle_count=len(vehicles),
                intruder_count=visible_intruder_count,
                total_entries=total_entries,
                card_y=args.card_y,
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
    print(f"\n[DONE] {out_path}  ({frame_idx} frames, {elapsed:.0f}s, {total_entries} entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
