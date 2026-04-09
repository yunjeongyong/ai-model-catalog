#!/usr/bin/env python3
"""
ROI Intrusion Indicator (YOLO-based, standalone) — WARNING version.

M-19: 물류 창고 제한구역 침입 감지
  - WARNING 등급: 안전수칙 위반 (침입)
  - Alert.gif 사용, 빨간 오버레이 없음

Usage:
  python run_yolo_invasion_indicator.py \
    --video /path/to/video.mp4 \
    --polygon-json /path/to/points.json \
    --model /path/to/yolov12l.pt \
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


def _load_polygon(json_path: str, *, frame_w: int, frame_h: int) -> List[np.ndarray]:
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))

    pts_list: List[List[List[float]]] = []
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

    contours: List[np.ndarray] = []
    for pts in pts_list:
        arr = np.array([[float(p[0]) / src_w * frame_w, float(p[1]) / src_h * frame_h] for p in pts if len(p) >= 2],
                       dtype=np.int32)
        if len(arr) >= 3:
            contours.append(arr.reshape((-1, 1, 2)))
    if not contours:
        raise ValueError(f"Empty polygon after conversion: {json_path}")
    return contours


def _build_roi_mask(contours: List[np.ndarray], *, w: int, h: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if contours:
        cv2.fillPoly(mask, contours, 255)
    return mask


def _bbox_intersects_roi(mask: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                         foot_only: bool = False) -> bool:
    H, W = mask.shape[:2]
    if foot_only:
        foot_x = max(0, min(W - 1, (x1 + x2) // 2))
        foot_y = max(0, min(H - 1, y2))
        return bool(mask[foot_y, foot_x] > 0)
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


# ---------------------------------------------------------------------------
# Status card — WARNING style
# ---------------------------------------------------------------------------

def _draw_status_card(
    bgr: np.ndarray,
    *,
    status: str,
    person_count: int,
    intruder_count: int,
    entry_count: int,
) -> np.ndarray:
    is_alarm = status.upper() != "SAFE"
    accent = (255, 90, 90, 255) if is_alarm else (130, 220, 130, 255)
    accent_bgr = (0, 0, 255) if is_alarm else (0, 200, 0)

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

        cx, cy = 16, 16
        cw, ch_card = 360, 165
        pad = 14

        try:
            draw.rounded_rectangle((cx, cy, cx + cw, cy + ch_card), radius=10, fill=(20, 30, 35, 180))
        except Exception:
            draw.rectangle((cx, cy, cx + cw, cy + ch_card), fill=(20, 30, 35, 180))

        title = "WARNING MONITOR"
        draw.text((cx + pad, cy + pad), title, font=ft_title, fill=(230, 230, 230, 255))

        div_y = cy + pad + 26
        draw.line((cx + 12, div_y, cx + cw - 12, div_y), fill=(255, 255, 255, 120), width=1)

        rows = [
            ("Status", status.upper(), accent),
            ("Persons", str(person_count), (200, 200, 200, 255)),
            ("Intruders", str(intruder_count), accent if intruder_count > 0 else (200, 200, 200, 255)),
            ("Total Entries", str(entry_count), (200, 200, 200, 255)),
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
        cv2.rectangle(viz, (14, 14), (370, 175), (20, 30, 35), -1)
        _put_pil_text(viz, "WARNING MONITOR", (28, 18), font_size=14, color_bgr=(230, 230, 230))
        _put_pil_text(viz, f"Status: {status}", (28, 41), font_size=13, color_bgr=accent_bgr)
        _put_pil_text(viz, f"Persons: {person_count}  Intruders: {intruder_count}", (28, 62),
                      font_size=12, color_bgr=(200, 200, 200))
        _put_pil_text(viz, f"Total entries: {entry_count}", (28, 82),
                      font_size=12, color_bgr=(200, 200, 200))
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
    ap = argparse.ArgumentParser(description="YOLO-based ROI intrusion indicator — WARNING version (M-19)")
    ap.add_argument("--video", required=True, help="Input video path")
    ap.add_argument("--polygon-json", required=True, help="ROI polygon JSON")
    ap.add_argument("--model", default="/raid/DATA/yyj/yyj/aimodels/models/yolov12l.pt", help="YOLO model path")
    ap.add_argument("--out-dir", default="/raid/DATA/yyj/yyj/aimodels/output", help="Output directory")
    ap.add_argument("--out-name", default="", help="Output filename (default: invasion_<video_stem>.mp4)")

    ap.add_argument("--conf", type=float, default=0.50, help="Detection confidence threshold")
    ap.add_argument("--imgsz", type=int, default=1280, help="YOLO input size")
    ap.add_argument("--classes", default="0", help="COCO class IDs (0=person)")

    ap.add_argument("--safe-gif", default="/raid/DATA/yyj/yyj/aimodels/data/animation/Green Security Camera.gif")
    ap.add_argument("--alarm-gif", default="/raid/DATA/yyj/yyj/aimodels/data/animation/Alert.gif")
    ap.add_argument("--gif-size", type=int, default=160)
    ap.add_argument("--gif-margin", type=int, default=12)

    ap.add_argument("--foot-only", action="store_true", default=True, help="Check only foot position (bottom-center of bbox)")
    ap.add_argument("--no-foot-only", action="store_false", dest="foot_only")
    ap.add_argument("--polygon-alpha", type=float, default=0.15, help="ROI overlay transparency")
    ap.add_argument("--alarm-hold-sec", type=float, default=3.0, help="Minimum alarm duration (seconds)")
    ap.add_argument("--force-alarm-start", type=float, default=-1.0, help="Force alarm ON from this second")
    ap.add_argument("--force-alarm-end", type=float, default=-1.0, help="Force alarm OFF after this second")
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--max-sec", type=float, default=0.0, help="Max seconds to process (0=all)")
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
    out_name = args.out_name or f"invasion_{video_path.stem}.mp4"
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

    contours = _load_polygon(str(polygon_path), frame_w=W, frame_h=H)
    roi_mask = _build_roi_mask(contours, w=W, h=H)

    safe_gif = GifIndicator(args.safe_gif)
    alarm_gif = GifIndicator(args.alarm_gif)

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create VideoWriter: {out_path}")

    if args.start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start_sec * 1000.0)

    alarm_latched = False
    last_alarm_sec = -1e9
    entry_count = 0
    prev_inside: dict[int, bool] = {}
    intruder_grace: dict[int, int] = {}
    grace_frames = int(fps * 0.5)
    frame_idx = 0
    max_frames = int(args.max_sec * fps) if args.max_sec > 0 else 0

    print(f"[INFO] Video: {video_path.name} ({W}x{H} @ {fps:.1f}fps, {total_frames} frames)")
    print(f"[INFO] ROI polygons: {len(contours)}")
    print(f"[INFO] Model: {model_path.name}")
    print(f"[INFO] Alert level: WARNING")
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

            overlay = viz.copy()
            for c in contours:
                cv2.fillPoly(overlay, [c], (0, 0, 255))
                cv2.polylines(overlay, [c], True, (255, 255, 255), 2, cv2.LINE_AA)
            alpha = float(np.clip(args.polygon_alpha, 0.0, 1.0))
            cv2.addWeighted(overlay, alpha, viz, 1.0 - alpha, 0.0, dst=viz)

            raw_inside: set[int] = set()
            for x1, y1, x2, y2, conf, tid in persons:
                if _bbox_intersects_roi(roi_mask, x1, y1, x2, y2, foot_only=args.foot_only):
                    raw_inside.add(tid)

            active_tids = {tid for *_, tid in persons}
            inside_now: set[int] = set()
            for tid in active_tids:
                if tid in raw_inside:
                    intruder_grace[tid] = grace_frames
                    inside_now.add(tid)
                else:
                    remaining = intruder_grace.get(tid, 0)
                    if remaining > 0:
                        intruder_grace[tid] = remaining - 1
                        inside_now.add(tid)
                    else:
                        intruder_grace.pop(tid, None)
            for tid in list(intruder_grace):
                if tid not in active_tids:
                    del intruder_grace[tid]

            intruder_count = len(inside_now)

            for tid in inside_now:
                if not prev_inside.get(tid, False):
                    entry_count += 1
                prev_inside[tid] = True
            for x1, y1, x2, y2, conf, tid in persons:
                if tid not in inside_now:
                    prev_inside[tid] = False

            force_on = (args.force_alarm_start >= 0 and args.force_alarm_end > args.force_alarm_start
                        and args.force_alarm_start <= t_sec <= args.force_alarm_end and len(persons) > 0)
            if force_on:
                inside_now = active_tids.copy()
                intruder_count = len(persons)

            intrusion_on = intruder_count > 0
            if intrusion_on:
                last_alarm_sec = t_sec
                alarm_latched = True

            hold_active = (t_sec - last_alarm_sec) <= args.alarm_hold_sec and last_alarm_sec > -1e8
            any_person = len(persons) > 0
            if alarm_latched and any_person and not intrusion_on and not hold_active:
                alarm_latched = False

            alarm_on = intrusion_on or alarm_latched or hold_active

            if intrusion_on:
                red_overlay = viz.copy()
                red_overlay[:] = (0, 0, 255)
                cv2.addWeighted(red_overlay, 0.25, viz, 0.75, 0, dst=viz)

            for x1, y1, x2, y2, conf, tid in persons:
                is_intruder = tid in inside_now
                color = (0, 0, 255) if is_intruder else (0, 255, 0)
                cv2.rectangle(viz, (x1, y1), (x2, y2), color, 2)

            status_txt = "WARNING - INTRUSION" if alarm_on else "SAFE"
            viz = _draw_status_card(viz, status=status_txt, person_count=len(persons),
                                    intruder_count=intruder_count, entry_count=entry_count)

            gif = (alarm_gif if alarm_on else safe_gif).render(t_sec, args.gif_size)
            if gif is not None:
                _overlay_bgra(viz, gif, args.gif_margin, H - args.gif_size - args.gif_margin)

            writer.write(viz)
            frame_idx += 1

            if frame_idx % 50 == 0:
                print(f"  [{frame_idx}/{total_frames}] t={t_sec:.1f}s  persons={len(persons)}  intruders={intruder_count}  entries={entry_count}")

    finally:
        cap.release()
        writer.release()

    _reencode_h264(out_path, fps)
    print(f"\n[DONE] {out_path}  ({frame_idx} frames, {entry_count} total entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
