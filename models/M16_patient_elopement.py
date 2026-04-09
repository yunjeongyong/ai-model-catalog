#!/usr/bin/env python3
"""
Patient Unauthorized Exit Indicator (YOLO-based) — Dual-Zone WARNING version.

M-16: 환자 무단 이탈 감지 (Patient Unauthorized Exit Detection)
  - 이중 구역: Buffer Zone (접근 주의) + Exit Door Zone (무단 이탈)
  - Buffer Zone 진입 → CAUTION (주의)
  - Exit Door Zone 진입 → WARNING (경고)
  - Alert.gif 사용

Usage:
  python run_yolo_patient_exit_indicator.py \\
    --video /path/to/video.mp4 \\
    --polygon-json /path/to/exit_zone.json \\
    --model /path/to/yolov12l.pt \\
    --out-dir /path/to/output
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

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
    result = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    np.copyto(img, result)
    return img


def _load_dual_zones(json_path: str, *, frame_w: int, frame_h: int):
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    img_size = data.get("image_size")
    src_w = int(img_size[0]) if isinstance(img_size, list) and len(img_size) == 2 else frame_w
    src_h = int(img_size[1]) if isinstance(img_size, list) and len(img_size) == 2 else frame_h

    buffer_contours: List[np.ndarray] = []
    door_contours: List[np.ndarray] = []

    polys = data.get("polygons", [])
    for poly in polys:
        pts = poly.get("points", [])
        if len(pts) < 3:
            continue
        arr = np.array([[float(p[0]) / src_w * frame_w, float(p[1]) / src_h * frame_h]
                        for p in pts if len(p) >= 2], dtype=np.int32)
        contour = arr.reshape((-1, 1, 2))
        label = poly.get("label", "")
        if label == "buffer_zone" or poly.get("id") == 0:
            buffer_contours.append(contour)
        elif label == "exit_door_zone" or poly.get("id") == 1:
            door_contours.append(contour)

    if not buffer_contours and not door_contours:
        raise ValueError(f"No valid dual zones in {json_path}")
    return buffer_contours, door_contours


def _build_roi_mask(contours: List[np.ndarray], *, w: int, h: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if contours:
        cv2.fillPoly(mask, contours, 255)
    return mask


def _foot_in_roi(mask: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> bool:
    H, W = mask.shape[:2]
    foot_x = max(0, min(W - 1, (x1 + x2) // 2))
    foot_y = max(0, min(H - 1, y2))
    return bool(mask[foot_y, foot_x] > 0)


def _any_foot_in_roi(mask: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> bool:
    """Check left foot, center foot, right foot — any one in ROI triggers True."""
    H, W = mask.shape[:2]
    fy = max(0, min(H - 1, y2))
    for fx in [x1, (x1 + x2) // 2, x2]:
        fx = max(0, min(W - 1, fx))
        if mask[fy, fx] > 0:
            return True
    return False


def _bbox_intersects_roi(mask: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> bool:
    H, W = mask.shape[:2]
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(W, x2), min(H, y2)
    if x2c <= x1c or y2c <= y1c:
        return False
    return bool(np.any(mask[y1c:y2c, x1c:x2c] > 0))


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


def _draw_status_card(
    bgr: np.ndarray,
    *,
    status: str,
    person_count: int,
    in_buffer: int,
    in_door: int,
    exit_attempts: int,
) -> np.ndarray:
    s_upper = status.upper()
    is_sos = "SOS" in s_upper
    is_caution = "CAUTION" in s_upper
    if is_sos:
        accent = (255, 60, 60, 255)
    elif is_caution:
        accent = (90, 200, 255, 255)
    else:
        accent = (130, 220, 130, 255)

    try:
        from PIL import Image, ImageDraw, ImageFont

        h, w = bgr.shape[:2]
        base = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        dejavu_b = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        dejavu = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        try:
            ft_title = ImageFont.truetype(dejavu_b, 20)
            ft_label = ImageFont.truetype(dejavu, 15)
            ft_value = ImageFont.truetype(dejavu_b, 17)
        except Exception:
            ft_title = ft_label = ft_value = ImageFont.load_default()

        cx, cy = 10, 10
        cw, ch_card = 500, 185
        pad = 14

        try:
            draw.rounded_rectangle((cx, cy, cx + cw, cy + ch_card), radius=10, fill=(20, 30, 35, 255))
        except Exception:
            draw.rectangle((cx, cy, cx + cw, cy + ch_card), fill=(20, 30, 35, 255))

        title = "PATIENT EXIT MONITOR"
        draw.text((cx + pad, cy + pad), title, font=ft_title, fill=(230, 230, 230, 255))

        div_y = cy + pad + 26
        draw.line((cx + 12, div_y, cx + cw - 12, div_y), fill=(255, 255, 255, 120), width=1)

        rows = [
            ("Status", s_upper, accent),
            ("Persons", str(person_count), (200, 200, 200, 255)),
            ("Buffer Zone", str(in_buffer), (90, 200, 255, 255) if in_buffer > 0 else (200, 200, 200, 255)),
            ("Exit Door Zone", str(in_door), (255, 90, 90, 255) if in_door > 0 else (200, 200, 200, 255)),
            ("Exit Attempts", str(exit_attempts), (200, 200, 200, 255)),
        ]
        ry = div_y + 7
        for label, val, color in rows:
            draw.text((cx + pad, ry), f"{label}:", font=ft_label, fill=(180, 180, 180, 255))
            bbox = draw.textbbox((0, 0), val, font=ft_value)
            vw = bbox[2] - bbox[0]
            draw.text((cx + cw - pad - vw, ry - 1), val, font=ft_value, fill=color)
            ry += 22

        out = Image.alpha_composite(base, overlay).convert("RGB")
        return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)

    except Exception:
        viz = bgr.copy()
        cv2.rectangle(viz, (14, 14), (390, 190), (20, 30, 35), -1)
        _put_pil_text(viz, "PATIENT EXIT MONITOR", (28, 36 - 14 - 4), font_size=14, color_bgr=(230, 230, 230), bold=True)
        _put_pil_text(viz, f"Status: {status}", (28, 58 - 13 - 4), font_size=13, color_bgr=(0, 0, 255), bold=False)
        return viz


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


def main() -> int:
    ap = argparse.ArgumentParser(description="YOLO-based patient exit indicator — Dual-Zone (M-16)")
    ap.add_argument("--video", required=True, help="Input video path")
    ap.add_argument("--polygon-json", required=True, help="Dual-zone ROI polygon JSON")
    ap.add_argument("--model", default="/raid/DATA/yyj/yyj/aimodels/models/yolov12l.pt")
    ap.add_argument("--out-dir", default="/raid/DATA/yyj/yyj/aimodels/output")
    ap.add_argument("--out-name", default="")

    ap.add_argument("--conf", type=float, default=0.50)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--classes", default="0")

    ap.add_argument("--safe-gif", default="/raid/DATA/yyj/yyj/aimodels/data/animation/Green Security Camera.gif")
    ap.add_argument("--caution-gif", default="/raid/DATA/yyj/yyj/aimodels/data/animation/Alert.gif")
    ap.add_argument("--sos-gif", default="/raid/DATA/yyj/yyj/aimodels/data/animation/Sos animation.gif")
    ap.add_argument("--gif-size", type=int, default=160)
    ap.add_argument("--gif-margin", type=int, default=12)
    ap.add_argument("--red-overlay-alpha", type=float, default=0.35)

    ap.add_argument("--polygon-alpha", type=float, default=0.15)
    ap.add_argument("--roi-color", default="red", choices=["red", "blue", "green", "yellow"],
                     help="ROI zone fill color")
    ap.add_argument("--roi-label", default="", help="Text label to display on the ROI zone")
    ap.add_argument("--alarm-hold-sec", type=float, default=3.0)
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--max-sec", type=float, default=0.0)
    ap.add_argument("--danger-zone", default="", help="Danger zone polygon as x1,y1,x2,y2,... (always red)")
    ap.add_argument("--danger-zone-alpha", type=float, default=0.25)
    args = ap.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    polygon_path = Path(args.polygon_json)
    if not polygon_path.exists():
        raise FileNotFoundError(f"Polygon JSON not found: {polygon_path}")
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = args.out_name or f"exit_M16_{video_path.stem}.mp4"
    out_path = out_dir / out_name

    classes = [int(c.strip()) for c in args.classes.split(",") if c.strip()]

    from ultralytics import YOLO
    model = YOLO(str(model_path))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    buffer_contours, door_contours = _load_dual_zones(str(polygon_path), frame_w=W, frame_h=H)
    buffer_mask = _build_roi_mask(buffer_contours, w=W, h=H)
    door_mask = _build_roi_mask(door_contours, w=W, h=H)

    danger_zone_pts: np.ndarray | None = None
    if args.danger_zone:
        coords = [float(v) for v in args.danger_zone.split(",")]
        pairs = [(coords[i], coords[i + 1]) for i in range(0, len(coords) - 1, 2)]
        danger_zone_pts = np.array(pairs, dtype=np.int32)

    safe_gif = GifIndicator(args.safe_gif)
    caution_gif = GifIndicator(args.caution_gif)
    sos_gif = GifIndicator(args.sos_gif)

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create VideoWriter: {out_path}")

    if args.start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start_sec * 1000.0)

    warning_latched = False
    last_warning_sec = -1e9
    exit_attempts = 0
    prev_in_door: dict[int, bool] = {}
    frame_idx = 0
    max_frames = int(args.max_sec * fps) if args.max_sec > 0 else 0

    print(f"[INFO] Video: {video_path.name} ({W}x{H} @ {fps:.1f}fps, {total_frames} frames)")
    print(f"[INFO] Buffer Zone polygons: {len(buffer_contours)}")
    print(f"[INFO] Exit Door Zone polygons: {len(door_contours)}")
    print(f"[INFO] Model: {model_path.name}")
    print(f"[INFO] Output: {out_path}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if max_frames > 0 and frame_idx >= max_frames:
                break

            t_sec = frame_idx / max(fps, 1e-6)

            results = model.predict(frame, imgsz=args.imgsz, conf=args.conf, classes=classes, verbose=False)

            persons: list[Tuple[int, int, int, int, float, int]] = []
            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
                confs = boxes.conf.cpu().numpy().astype(np.float32)
                track_ids = list(range(len(xyxy)))
                if hasattr(boxes, 'id') and boxes.id is not None:
                    track_ids = boxes.id.cpu().numpy().astype(int).tolist()
                for i, (x1, y1, x2, y2) in enumerate(xyxy):
                    persons.append((int(x1), int(y1), int(x2), int(y2), float(confs[i]), int(track_ids[i])))

            viz = frame.copy()

            # Cinematic letterbox masking (top & bottom)
            viz[0:55, :] = 0
            viz[H - 55:, :] = 0

            # --- Draw ROI zones (exit door only) ---
            _color_map = {"red": (0, 0, 255), "blue": (255, 0, 0), "green": (0, 255, 0), "yellow": (0, 255, 255)}
            roi_bgr = _color_map.get(args.roi_color, (0, 0, 255))
            zone_overlay = viz.copy()
            alpha = float(np.clip(args.polygon_alpha, 0.0, 1.0))
            for c in door_contours:
                cv2.fillPoly(zone_overlay, [c], roi_bgr)
                cv2.polylines(zone_overlay, [c], True, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.addWeighted(zone_overlay, alpha, viz, 1.0 - alpha, 0.0, dst=viz)

            # --- Check each person against both zones ---
            in_buffer_now: set[int] = set()
            in_door_now: set[int] = set()
            buffer_count = 0
            door_count = 0

            for x1, y1, x2, y2, conf, tid in persons:
                foot_in_buffer = _foot_in_roi(buffer_mask, x1, y1, x2, y2)
                foot_in_door = _any_foot_in_roi(door_mask, x1, y1, x2, y2)
                if foot_in_door:
                    in_door_now.add(tid)
                    door_count += 1
                elif foot_in_buffer:
                    in_buffer_now.add(tid)
                    buffer_count += 1

            for tid in in_door_now:
                if not prev_in_door.get(tid, False):
                    exit_attempts += 1
                prev_in_door[tid] = True
            for x1, y1, x2, y2, conf, tid in persons:
                if tid not in in_door_now:
                    prev_in_door[tid] = False

            door_intrusion = door_count > 0
            if door_intrusion:
                last_warning_sec = t_sec
                warning_latched = True

            hold_active = (t_sec - last_warning_sec) <= args.alarm_hold_sec and last_warning_sec > -1e8
            any_person = len(persons) > 0
            if warning_latched and any_person and not door_intrusion and not hold_active:
                warning_latched = False

            warning_on = door_intrusion or warning_latched or hold_active
            caution_on = buffer_count > 0 and not warning_on

            # --- Determine alert level ---
            if warning_on:
                alert_level = "SOS"
            elif caution_on:
                alert_level = "CAUTION"
            else:
                alert_level = "SAFE"

            if danger_zone_pts is not None and len(persons) > 0:
                dz_overlay = viz.copy()
                cv2.fillPoly(dz_overlay, [danger_zone_pts], (0, 0, 255))
                a = args.danger_zone_alpha
                viz = cv2.addWeighted(dz_overlay, a, viz, 1.0 - a, 0)

            # --- ROI zone label text (top of polygon) ---
            if args.roi_label and door_contours:
                for c in door_contours:
                    pts = c.reshape(-1, 2)
                    cx_roi = int(pts[:, 0].mean())
                    top_y = int(pts[:, 1].min())
                    mid_y = int(pts[:, 1].mean())
                    label_y = top_y + (mid_y - top_y) // 4
                    _put_pil_text(viz, args.roi_label, (cx_roi - len(args.roi_label) * 5, label_y),
                                  font_size=18, color_bgr=(255, 255, 255), bold=True)

            # --- Person bboxes ---
            for x1, y1, x2, y2, conf, tid in persons:
                in_exit = tid in in_door_now
                in_buf = tid in in_buffer_now
                if in_exit:
                    bbox_color = (0, 0, 255)
                elif in_buf:
                    bbox_color = (0, 165, 255)
                else:
                    bbox_color = (0, 255, 0)
                cv2.rectangle(viz, (x1, y1), (x2, y2), bbox_color, 2)

            # --- Full-screen red overlay for SOS ---
            if alert_level == "SOS":
                red_alpha = max(0.0, min(1.0, float(args.red_overlay_alpha)))
                red_layer = np.zeros_like(viz)
                red_layer[:] = (0, 0, 255)
                viz = cv2.addWeighted(red_layer, red_alpha, viz, 1.0 - red_alpha, 0)

            # --- Status card ---
            if alert_level == "SOS":
                status_txt = "SOS - UNAUTHORIZED EXIT"
            elif alert_level == "CAUTION":
                status_txt = "CAUTION - APPROACHING EXIT"
            else:
                status_txt = "SAFE"

            viz = _draw_status_card(viz, status=status_txt, person_count=len(persons),
                                    in_buffer=buffer_count, in_door=door_count,
                                    exit_attempts=exit_attempts)

            if alert_level == "SOS":
                gif = sos_gif.render(t_sec, args.gif_size)
                if gif is not None:
                    _overlay_bgra(viz, gif, args.gif_margin, H - args.gif_size - args.gif_margin)

            writer.write(viz)
            frame_idx += 1

            if frame_idx % 50 == 0:
                print(f"  [{frame_idx}/{total_frames}] t={t_sec:.1f}s  persons={len(persons)}  "
                      f"buffer={buffer_count}  door={door_count}  exits={exit_attempts}  level={alert_level}")

    finally:
        cap.release()
        writer.release()

    _reencode_h264(out_path, fps)
    print(f"\n[DONE] {out_path}  ({frame_idx} frames, {exit_attempts} total exit attempts)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
