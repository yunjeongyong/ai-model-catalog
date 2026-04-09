#!/usr/bin/env python3
"""
Excavator swing-radius invasion indicator — SOS version.

M-51: 장비 작업반경 접근 금지 구역 침입 경보
  - SOS 등급: 작업반경 침입 (발 기반 감지)
  - Sos animation.gif 사용, 전체화면 빨간 오버레이
  - ROI: 파란색 반투명
  - Person bbox: 초록(안전) / 빨강(침입)
"""

from __future__ import annotations

import argparse
import json
import subprocess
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


PERSON_CLASS = 0
VEHICLE_CLASSES = [2, 5, 7]  # car, bus, truck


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
        arr = np.array(
            [[float(p[0]) / src_w * frame_w, float(p[1]) / src_h * frame_h] for p in pts if len(p) >= 2],
            dtype=np.int32,
        )
        if len(arr) >= 3:
            contours.append(arr.reshape((-1, 1, 2)))
    return contours


def _build_roi_mask(contours: List[np.ndarray], *, w: int, h: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if contours:
        cv2.fillPoly(mask, contours, 255)
    return mask


def _any_foot_in_roi(mask: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> bool:
    H, W = mask.shape[:2]
    fy = max(0, min(H - 1, y2))
    for fx in [x1, (x1 + x2) // 2, x2]:
        fx = max(0, min(W - 1, fx))
        if mask[fy, fx] > 0:
            return True
    return False


def _containment_ratio(px1, py1, px2, py2, vx1, vy1, vx2, vy2) -> float:
    ix1, iy1 = max(px1, vx1), max(py1, vy1)
    ix2, iy2 = min(px2, vx2), min(py2, vy2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    pa = (px2 - px1) * (py2 - py1)
    return (ix2 - ix1) * (iy2 - iy1) / pa if pa > 0 else 0.0


def _is_inside_vehicle(px1, py1, px2, py2, vehicles, *, thresh=0.80, max_area=10000) -> bool:
    if (px2 - px1) * (py2 - py1) >= max_area:
        return False
    for vx1, vy1, vx2, vy2, _ in vehicles:
        if _containment_ratio(px1, py1, px2, py2, vx1, vy1, vx2, vy2) >= thresh:
            return True
    return False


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
# Status card — WARNING style (174 layout)
# ---------------------------------------------------------------------------

def _draw_swing_card(bgr: np.ndarray, *, total_persons: int, in_zone: int, status_txt: str) -> np.ndarray:
    s_upper = status_txt.strip().upper()
    is_sos = "SOS" in s_upper
    if is_sos:
        accent = (255, 60, 60, 255)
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

        cx, cy = w - 510, 10
        cw = 500
        pad = 14

        rows = [
            ("Status:", s_upper, accent),
            ("Persons:", str(total_persons), (200, 200, 200, 255)),
            ("In-Zone:", str(in_zone), (255, 90, 90, 255) if in_zone > 0 else (200, 200, 200, 255)),
        ]
        ch_card = pad + 26 + 6 + len(rows) * 22 + pad

        try:
            draw.rounded_rectangle((cx, cy, cx + cw, cy + ch_card), radius=10, fill=(20, 30, 35, 255))
        except Exception:
            draw.rectangle((cx, cy, cx + cw, cy + ch_card), fill=(20, 30, 35, 255))

        title = "EQUIPMENT ZONE MONITOR"
        draw.text((cx + pad, cy + pad), title, font=ft_title, fill=(230, 230, 230, 255))

        div_y = cy + pad + 26
        draw.line((cx + 12, div_y, cx + cw - 12, div_y), fill=(255, 255, 255, 120), width=1)

        ry = div_y + 7
        for label, val, color in rows:
            draw.text((cx + pad, ry), label, font=ft_label, fill=(180, 180, 180, 255))
            bbox = draw.textbbox((0, 0), val, font=ft_value)
            vw = bbox[2] - bbox[0]
            draw.text((cx + cw - pad - vw, ry - 1), val, font=ft_value, fill=color)
            ry += 22

        out = Image.alpha_composite(base, overlay).convert("RGB")
        return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
    except Exception:
        viz = bgr.copy()
        h_f, w_f = viz.shape[:2]
        cv2.rectangle(viz, (14, 14), (370, 130), (20, 30, 35), -1)
        _put_pil_text(viz, "EQUIPMENT ZONE MONITOR", (28, 23), font_size=14, color_bgr=(230, 230, 230))
        _put_pil_text(viz, f"Status: {s_upper}", (28, 58), font_size=13, color_bgr=(0, 0, 255) if is_sos else (0, 255, 0))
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
    ap = argparse.ArgumentParser(description="Swing-radius invasion indicator (174 style) — WARNING version (M-51)")
    ap.add_argument("--video", required=True)
    ap.add_argument("--polygon-json", required=True)
    ap.add_argument("--model", default="/raid/DATA/yyj/yyj/aimodels/models/yolov12l.pt")
    ap.add_argument("--out-dir", default="/raid/DATA/yyj/yyj/aimodels/output")
    ap.add_argument("--out-name", default="")

    ap.add_argument("--conf", type=float, default=0.60)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--contain-thresh", type=float, default=0.80)
    ap.add_argument("--max-invehicle-area", type=int, default=10000)

    ap.add_argument("--safe-gif", default="/raid/DATA/yyj/yyj/aimodels/data/animation/Green Security Camera.gif")
    ap.add_argument("--alarm-gif", default="/raid/DATA/yyj/yyj/aimodels/data/animation/Sos animation.gif")
    ap.add_argument("--gif-size", type=int, default=120)
    ap.add_argument("--gif-margin", type=int, default=15)

    ap.add_argument("--polygon-alpha", type=float, default=0.22)
    ap.add_argument("--roi-color", default="blue")
    ap.add_argument("--red-overlay-alpha", type=float, default=0.35)
    ap.add_argument("--alarm-hold-sec", type=float, default=5.0)
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--max-sec", type=float, default=0.0)
    args = ap.parse_args()

    video_path = Path(args.video)
    polygon_path = Path(args.polygon_json)
    model_path = Path(args.model)
    for p, n in [(video_path, "Video"), (polygon_path, "Polygon"), (model_path, "Model")]:
        if not p.exists():
            raise FileNotFoundError(f"{n} not found: {p}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = args.out_name or f"swing_invasion_{video_path.stem}.mp4"
    out_path = out_dir / out_name

    from ultralytics import YOLO
    model = YOLO(str(model_path))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    contours = _load_polygon(str(polygon_path), frame_w=W, frame_h=H)
    roi_mask = _build_roi_mask(contours, w=W, h=H)

    safe_gif = GifIndicator(args.safe_gif)
    alarm_gif = GifIndicator(args.alarm_gif)

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if args.start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start_sec * 1000.0)

    alarm_latched = False
    last_alarm_sec = -1e9
    frame_idx = 0
    max_frames = int(args.max_sec * fps) if args.max_sec > 0 else 0
    all_classes = [PERSON_CLASS] + VEHICLE_CLASSES
    last_bbox = None
    bbox_hold_frames = 0
    BBOX_HOLD_MAX = int(fps * 0.5)

    print(f"[INFO] Video: {video_path.name} ({W}x{H} @ {fps:.1f}fps, {total_frames} frames)")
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

            results = model.predict(frame, imgsz=args.imgsz, conf=args.conf, classes=all_classes, verbose=False)

            persons_raw: list[Tuple[int, int, int, int, float]] = []
            vehicles: list[Tuple[int, int, int, int, float]] = []

            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
                confs = boxes.conf.cpu().numpy().astype(np.float32)
                clss = boxes.cls.cpu().numpy().astype(int)

                for i in range(len(xyxy)):
                    x1, y1, x2, y2 = int(xyxy[i][0]), int(xyxy[i][1]), int(xyxy[i][2]), int(xyxy[i][3])
                    c = float(confs[i])
                    if int(clss[i]) == PERSON_CLASS:
                        persons_raw.append((x1, y1, x2, y2, c))
                    elif int(clss[i]) in VEHICLE_CLASSES:
                        vehicles.append((x1, y1, x2, y2, c))

            persons: list[Tuple[int, int, int, int, float]] = []
            for px1, py1, px2, py2, pc in persons_raw:
                if _is_inside_vehicle(px1, py1, px2, py2, vehicles,
                                      thresh=args.contain_thresh,
                                      max_area=args.max_invehicle_area):
                    continue
                persons.append((px1, py1, px2, py2, pc))

            viz = frame.copy()
            BAR_H = 38
            viz[0:BAR_H, :] = 0
            viz[H-BAR_H:H, :] = 0

            _color_map = {"red": (0, 0, 255), "blue": (255, 0, 0), "green": (0, 255, 0), "yellow": (0, 255, 255)}
            roi_bgr = _color_map.get(args.roi_color, (255, 0, 0))
            zone_overlay = viz.copy()
            alpha = float(np.clip(args.polygon_alpha, 0.0, 1.0))
            for c in contours:
                cv2.fillPoly(zone_overlay, [c], roi_bgr)
                cv2.polylines(zone_overlay, [c], True, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.addWeighted(zone_overlay, alpha, viz, 1.0 - alpha, 0.0, dst=viz)

            inside_set: set[int] = set()
            for i, (px1, py1, px2, py2, pc) in enumerate(persons):
                if _any_foot_in_roi(roi_mask, px1, py1, px2, py2):
                    inside_set.add(i)

            intrusion_on = len(inside_set) > 0
            if intrusion_on:
                last_alarm_sec = t_sec
                alarm_latched = True

            hold_active = (t_sec - last_alarm_sec) <= args.alarm_hold_sec and last_alarm_sec > -1e8
            any_person = len(persons) > 0
            if alarm_latched and any_person and not intrusion_on and not hold_active:
                alarm_latched = False
                last_alarm_sec = -1e9

            alarm_on = intrusion_on or alarm_latched or hold_active

            if alarm_on:
                red_layer = np.zeros_like(viz)
                red_layer[:] = (0, 0, 255)
                r_alpha = max(0.0, min(1.0, args.red_overlay_alpha))
                viz = cv2.addWeighted(red_layer, r_alpha, viz, 1.0 - r_alpha, 0)

            draw_box = None
            if persons:
                largest_idx = max(range(len(persons)),
                                  key=lambda j: (persons[j][2] - persons[j][0]) * (persons[j][3] - persons[j][1]))
                bx1, by1, bx2, by2 = persons[largest_idx][:4]
                area = (bx2 - bx1) * (by2 - by1)
                if area >= 5000:
                    draw_box = (bx1, by1, bx2, by2)
                    last_bbox = draw_box
                    bbox_hold_frames = 0
            if draw_box is None and last_bbox is not None and bbox_hold_frames < BBOX_HOLD_MAX:
                draw_box = last_bbox
                bbox_hold_frames += 1

            if draw_box:
                px1, py1, px2, py2 = draw_box
                col = (0, 0, 255) if alarm_on else (0, 255, 0)
                cv2.rectangle(viz, (px1, py1), (px2, py2), col, 2)

            status_txt = "SOS - INTRUSION" if alarm_on else "SAFE"
            viz = _draw_swing_card(viz, total_persons=len(persons), in_zone=len(inside_set), status_txt=status_txt)

            gif = (alarm_gif if alarm_on else safe_gif).render(t_sec, args.gif_size)
            if gif is not None:
                _overlay_bgra(viz, gif, args.gif_margin, H - args.gif_size - 15)

            writer.write(viz)
            frame_idx += 1

            if frame_idx % 50 == 0:
                print(f"  [{frame_idx}/{total_frames}] t={t_sec:.1f}s  persons={len(persons)}  in_zone={len(inside_set)}  alarm={alarm_on}")

    finally:
        cap.release()
        writer.release()

    _reencode_h264(out_path, fps)
    print(f"\n[DONE] {out_path}  ({frame_idx} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
