#!/usr/bin/env python3
"""
ROI Intrusion Indicator (YOLO-based, standalone) — SOS version.

야간 시설 무단 침입 감지
  - SOS 등급: 초록 bbox(안전) → 빨간 bbox + 전체 빨간 오버레이 + SOS GIF(침입)

Usage:
  python run_yolo_invasion_indicator_sos.py \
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


def _load_polygon(json_path: str, *, frame_w: int, frame_h: int, label: str | None = None) -> List[np.ndarray]:
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))

    pts_list: List[List[List[float]]] = []
    polys = data.get("polygons")
    if isinstance(polys, list) and polys:
        for poly in polys:
            if isinstance(poly, dict) and isinstance(poly.get("points"), list):
                if label and poly.get("label") != label:
                    continue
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


def _bbox_in_contour(contour: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                     foot_only: bool = False) -> bool:
    """Check if bbox intersects polygon via pointPolygonTest (works with per-frame warped polygon)."""
    if foot_only:
        return cv2.pointPolygonTest(contour, ((x1 + x2) / 2.0, float(y2)), False) >= 0
    check_pts = [
        ((x1 + x2) / 2.0, float(y2)),
        ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
        (float(x1), float(y2)),
        (float(x2), float(y2)),
    ]
    return any(cv2.pointPolygonTest(contour, pt, False) >= 0 for pt in check_pts)


class CameraStabilizer:
    """Compensate camera shake by tracking scene features with optical flow."""

    def __init__(self):
        self.prev_gray: np.ndarray | None = None
        self.dx_acc = 0.0
        self.dy_acc = 0.0

    def update(self, frame: np.ndarray) -> None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.prev_gray is not None:
            prev_pts = cv2.goodFeaturesToTrack(
                self.prev_gray, maxCorners=300, qualityLevel=0.01, minDistance=10,
            )
            if prev_pts is not None and len(prev_pts) >= 6:
                cur_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                    self.prev_gray, gray, prev_pts, None,
                    winSize=(21, 21), maxLevel=3,
                )
                good = status.ravel() == 1
                if good.sum() >= 4:
                    M, _ = cv2.estimateAffinePartial2D(
                        prev_pts[good], cur_pts[good],
                        method=cv2.RANSAC, ransacReprojThreshold=5.0,
                    )
                    if M is not None:
                        self.dx_acc += M[0, 2]
                        self.dy_acc += M[1, 2]
        self.prev_gray = gray

    def warp_contour(self, base_contour: np.ndarray) -> np.ndarray:
        shifted = base_contour.copy().astype(np.float64)
        shifted[:, :, 0] += self.dx_acc
        shifted[:, :, 1] += self.dy_acc
        return shifted.astype(np.int32)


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

        try:
            ft_title = ImageFont.truetype(_FONT_BOLD, 20)
            ft_label = ImageFont.truetype(_FONT_REG, 15)
            ft_value = ImageFont.truetype(_FONT_BOLD, 17)
        except Exception:
            ft_title = ft_label = ft_value = ImageFont.load_default()

        cx, cy = 16, 60
        cw, ch_card = 360, 165
        pad = 14

        try:
            draw.rounded_rectangle((cx, cy, cx + cw, cy + ch_card), radius=10, fill=(20, 30, 35, 255))
        except Exception:
            draw.rectangle((cx, cy, cx + cw, cy + ch_card), fill=(20, 30, 35, 255))

        title = "SOS MONITOR"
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
        _put_pil_text(viz, "SOS MONITOR", (28, 18), font_size=14, color_bgr=(230, 230, 230))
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
    ap = argparse.ArgumentParser(description="YOLO-based ROI intrusion indicator — SOS version")
    ap.add_argument("--video", required=True, help="Input video path")
    ap.add_argument("--polygon-json", required=True, help="ROI polygon JSON")
    ap.add_argument("--model", default="/raid/DATA/yyj/yyj/aimodels/models/yolov12l.pt", help="YOLO model path")
    ap.add_argument("--out-dir", default="/raid/DATA/yyj/yyj/aimodels/output", help="Output directory")
    ap.add_argument("--out-name", default="", help="Output filename")

    ap.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    ap.add_argument("--imgsz", type=int, default=1280, help="YOLO input size")
    ap.add_argument("--classes", default="0", help="COCO class IDs (0=person)")

    ap.add_argument("--sos-gif", default="/raid/DATA/yyj/yyj/aimodels/data/animation/Sos animation.gif")
    ap.add_argument("--gif-size", type=int, default=100)
    ap.add_argument("--gif-margin", type=int, default=12)

    ap.add_argument("--foot-only", action="store_true", default=False)
    ap.add_argument("--alarm-hold-sec", type=float, default=3.0)
    ap.add_argument("--red-overlay-alpha", type=float, default=0.25)
    ap.add_argument("--polygon-alpha", type=float, default=0.0, help="ROI polygon overlay alpha (0=invisible)")
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--max-sec", type=float, default=0.0)
    ap.add_argument("--danger-zone", default="", help="Danger zone polygon as x1,y1,x2,y2,... (always red)")
    ap.add_argument("--danger-zone-alpha", type=float, default=0.18)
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

    detect_contours = _load_polygon(str(polygon_path), frame_w=W, frame_h=H, label="detection")
    if not detect_contours:
        detect_contours = _load_polygon(str(polygon_path), frame_w=W, frame_h=H)
    base_polygon = detect_contours[0].copy()

    poly_data = json.loads(Path(polygon_path).read_text(encoding="utf-8"))
    bl = poly_data.get("boundary_line")
    if bl and len(bl) == 2:
        img_sz = poly_data.get("image_size", [W, H])
        sw, sh = float(img_sz[0]), float(img_sz[1])
        base_line_pt1 = np.array([bl[0][0] / sw * W, bl[0][1] / sh * H], dtype=np.float64)
        base_line_pt2 = np.array([bl[1][0] / sw * W, bl[1][1] / sh * H], dtype=np.float64)
    else:
        base_line_pt1 = base_line_pt2 = None

    danger_zone_pts: np.ndarray | None = None
    if args.danger_zone:
        coords = [float(v) for v in args.danger_zone.split(",")]
        pairs = [(coords[i], coords[i + 1]) for i in range(0, len(coords) - 1, 2)]
        danger_zone_pts = np.array(pairs, dtype=np.int32)

    stabilizer = CameraStabilizer()

    sos_gif = GifIndicator(args.sos_gif)

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create VideoWriter: {out_path}")

    if args.start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start_sec * 1000.0)

    entry_count = 0
    person_was_in_zone: dict[int, bool] = {}
    prev_foot_side: dict[int, float] = {}
    breach_detected = False
    frame_idx = 0
    max_frames = int(args.max_sec * fps) if args.max_sec > 0 else 0

    print(f"[INFO] Video: {video_path.name} ({W}x{H} @ {fps:.1f}fps, {total_frames} frames)")
    print(f"[INFO] Safe zone: {len(base_polygon)} pts (exit = SOS), boundary line: {bl}")
    print(f"[INFO] Model: {model_path.name}")
    print(f"[INFO] Alert level: SOS")
    print(f"[INFO] Output: {out_path}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if max_frames > 0 and frame_idx >= max_frames:
                break

            t_sec = frame_idx / max(fps, 1e-6)

            stabilizer.update(frame)
            cur_polygon = stabilizer.warp_contour(base_polygon)
            if base_line_pt1 is not None:
                dx, dy = stabilizer.dx_acc, stabilizer.dy_acc
                lp1 = (int(base_line_pt1[0] + dx), int(base_line_pt1[1] + dy))
                lp2 = (int(base_line_pt2[0] + dx), int(base_line_pt2[1] + dy))
            else:
                lp1 = lp2 = None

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

            frame[:50, :750] = 0  # erase timestamp from source
            viz = frame.copy()

            intruder_count = 0
            for x1, y1, x2, y2, conf, tid in persons:
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0

                if lp1 is not None:
                    cross = ((lp2[0] - lp1[0]) * (cy - lp1[1])
                             - (lp2[1] - lp1[1]) * (cx - lp1[0]))
                    prev = prev_foot_side.get(tid)
                    prev_foot_side[tid] = cross
                    if prev is not None and ((prev < 0 and cross >= 0) or (prev > 0 and cross <= 0)):
                        intruder_count += 1
                        if not breach_detected:
                            entry_count += 1
                            breach_detected = True
                else:
                    in_zone = _bbox_in_contour(cur_polygon, x1, y1, x2, y2, foot_only=args.foot_only)
                    if in_zone:
                        person_was_in_zone[tid] = True
                    elif person_was_in_zone.get(tid, False):
                        intruder_count += 1
                        if not breach_detected:
                            entry_count += 1
                            breach_detected = True

            alarm_on = breach_detected and len(persons) > 0

            if danger_zone_pts is not None and not alarm_on:
                dz_overlay = viz.copy()
                cv2.fillPoly(dz_overlay, [danger_zone_pts], (0, 0, 255))
                a = args.danger_zone_alpha
                viz = cv2.addWeighted(dz_overlay, a, viz, 1.0 - a, 0)

            # Bounding box — largest person only
            bbox_color = (0, 0, 255) if alarm_on else (0, 255, 0)
            largest_idx, largest_area = -1, 0
            for i, (x1, y1, x2, y2, conf, tid) in enumerate(persons):
                area = (x2 - x1) * (y2 - y1)
                if area > largest_area:
                    largest_area = area
                    largest_idx = i
            if largest_idx >= 0:
                x1, y1, x2, y2, conf, tid = persons[largest_idx]
                cv2.rectangle(viz, (x1, y1), (x2, y2), bbox_color, 2)

            # Full red overlay when alarm
            if alarm_on:
                red_alpha = max(0.0, min(1.0, float(args.red_overlay_alpha)))
                red_layer = np.zeros_like(viz)
                red_layer[:] = (0, 0, 255)
                viz = cv2.addWeighted(red_layer, red_alpha, viz, 1.0 - red_alpha, 0)

            # Status card — SOS MONITOR
            status_txt = "SOS - INTRUSION DETECTED" if alarm_on else "SAFE"
            viz = _draw_status_card(viz, status=status_txt, person_count=len(persons),
                                    intruder_count=intruder_count, entry_count=entry_count)

            # SOS GIF when alarm
            if alarm_on:
                gif = sos_gif.render(t_sec, args.gif_size)
                if gif is not None:
                    _overlay_bgra(viz, gif, args.gif_margin, H - args.gif_size - 65)

            # Letterbox masking — top & bottom
            viz[0:55, :] = 0
            viz[H - 55:, :] = 0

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
