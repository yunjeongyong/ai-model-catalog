#!/usr/bin/env python3
"""
ROI Intrusion Indicator (SAM3-based) — SOS version.

M-20: 건설 위험구역 무단 접근 감지 (개구부/트렌치 추락 위험)
  - SOS 등급: 사람이 위험에 처한 경우
  - 알람 시 전체 화면 빨간 오버레이 + Sos animation.gif

Usage:
  python run_sam3_invasion_indicator.py \
    --video /path/to/video.mp4 \
    --polygon-json /path/to/points.json \
    --out-dir /path/to/output
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch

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


# ---------------------------------------------------------------------------
# ROI helpers
# ---------------------------------------------------------------------------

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
    if not contours:
        raise ValueError(f"Empty polygon after conversion: {json_path}")
    return contours


def _build_roi_mask(contours: List[np.ndarray], *, w: int, h: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if contours:
        cv2.fillPoly(mask, contours, 255)
    return mask


def _bbox_overlap_pct(mask: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> float:
    H, W = mask.shape[:2]
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(W, x2), min(H, y2)
    if x2c <= x1c or y2c <= y1c:
        return 0.0
    bbox_area = (x2 - x1) * (y2 - y1)
    if bbox_area <= 0:
        return 0.0
    overlap_pixels = int(np.sum(mask[y1c:y2c, x1c:x2c] > 0))
    return overlap_pixels / bbox_area * 100.0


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
# Status card — SOS style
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
        cw, ch_card = 360, 150
        pad = 14

        try:
            draw.rounded_rectangle((cx, cy, cx + cw, cy + ch_card), radius=10, fill=(20, 30, 35, 180))
        except Exception:
            draw.rectangle((cx, cy, cx + cw, cy + ch_card), fill=(20, 30, 35, 180))

        draw.text((cx + pad, cy + pad), "SOS MONITOR", font=ft_title, fill=(230, 230, 230, 255))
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
            bbox_t = draw.textbbox((0, 0), val, font=ft_value)
            vw = bbox_t[2] - bbox_t[0]
            draw.text((cx + cw - pad - vw, ry - 1), val, font=ft_value, fill=color)
            ry += 22

        out = Image.alpha_composite(base, overlay).convert("RGB")
        return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)

    except Exception:
        viz = bgr.copy()
        cv2.rectangle(viz, (14, 14), (370, 150), (20, 30, 35), -1)
        _put_pil_text(viz, "SOS MONITOR", (28, 36 - (14 + 4)), font_size=14, color_bgr=(230, 230, 230), bold=True)
        _put_pil_text(viz, f"Status: {status}", (28, 58 - (13 + 4)), font_size=13, color_bgr=accent_bgr, bold=True)
        _put_pil_text(viz, f"Persons: {person_count}  Intruders: {intruder_count}", (28, 78 - (12 + 4)),
                      font_size=12, color_bgr=(200, 200, 200), bold=False)
        _put_pil_text(viz, f"Entries: {entry_count}  Model: SAM3", (28, 98 - (12 + 4)),
                      font_size=12, color_bgr=(200, 200, 200), bold=False)
        return viz


# ---------------------------------------------------------------------------
# SAM3 Detector
# ---------------------------------------------------------------------------

class Sam3Detector:
    def __init__(self, checkpoint_path: str, sam3_lib_path: str, conf_th: float = 0.3):
        sys.path.insert(0, sam3_lib_path)
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        print("[SAM3] Loading model...")
        t0 = time.time()
        self._model = build_sam3_image_model(checkpoint_path=checkpoint_path, load_from_HF=False)
        self._processor = Sam3Processor(self._model)
        self.conf_th = conf_th
        print(f"[SAM3] Model loaded in {time.time()-t0:.1f}s")

    def detect(self, frame_bgr: np.ndarray, prompts: dict[str, str]) -> dict[str, list[tuple[int, int, int, int, float]]]:
        from PIL import Image
        pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        state = self._processor.set_image(pil)
        results: dict[str, list[tuple[int, int, int, int, float]]] = {}
        for label, prompt in prompts.items():
            detections: list[tuple[int, int, int, int, float]] = []
            try:
                out = self._processor.set_text_prompt(state=state, prompt=prompt)
                masks = out.get("masks", [])
                scores = out.get("scores", [])
                if torch.is_tensor(masks):
                    masks_np = masks.detach().cpu().numpy()
                    if masks_np.ndim == 4:
                        masks_np = masks_np[:, 0]
                elif isinstance(masks, np.ndarray):
                    masks_np = masks
                else:
                    masks_np = np.array([])
                if torch.is_tensor(scores):
                    s_list = scores.detach().cpu().flatten().tolist()
                else:
                    s_list = list(scores) if scores is not None else []
                n = min(len(masks_np), len(s_list)) if len(masks_np) > 0 else 0
                for i in range(n):
                    sc = float(s_list[i])
                    if sc < self.conf_th:
                        continue
                    mask = masks_np[i]
                    if mask.ndim == 3:
                        mask = mask[0]
                    ys, xs = np.where(mask > 0.5)
                    if len(xs) == 0:
                        continue
                    x1, y1 = int(xs.min()), int(ys.min())
                    x2, y2 = int(xs.max()), int(ys.max())
                    if (x2 - x1) < 10 or (y2 - y1) < 10:
                        continue
                    detections.append((x1, y1, x2, y2, sc))
            except Exception:
                pass
            results[label] = detections
        return results


# ---------------------------------------------------------------------------
# Re-encode
# ---------------------------------------------------------------------------

def _reencode_h264(src: Path, fps: float) -> None:
    tmp = src.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(src), "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-r", str(fps), "-vsync", "cfr", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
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

SAM3_PROMPTS = {"person": "person", "vehicle": "truck", "excavator": "excavator"}


def _iou(a, b):
    """IoU between two (x1,y1,x2,y2) boxes."""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    aa = (a[2]-a[0]) * (a[3]-a[1])
    ab = (b[2]-b[0]) * (b[3]-b[1])
    return inter / max(aa + ab - inter, 1e-6)


def _person_inside_vehicle_ratio(person, vehicle):
    """Fraction of person bbox area that overlaps with vehicle bbox."""
    ix1 = max(person[0], vehicle[0]); iy1 = max(person[1], vehicle[1])
    ix2 = min(person[2], vehicle[2]); iy2 = min(person[3], vehicle[3])
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    pa = max((person[2]-person[0]) * (person[3]-person[1]), 1)
    return inter / pa


def main() -> int:
    ap = argparse.ArgumentParser(description="SAM3-based ROI intrusion indicator — SOS version (M-20)")
    ap.add_argument("--video", required=True)
    ap.add_argument("--polygon-json", required=True)
    ap.add_argument("--out-dir", default="/raid/DATA/yyj/yyj/aimodels/output")
    ap.add_argument("--out-name", default="")

    ap.add_argument("--sam3-lib", default="/raid/DATA/yyj/yyj/detection_task/third_party/sam3")
    ap.add_argument("--sam3-ckpt", default="/raid/DATA/yyj/yyj/detection_task/models/sam3/sam3.pt")
    ap.add_argument("--sam3-conf", type=float, default=0.40)
    ap.add_argument("--sam3-every", type=int, default=1)

    ap.add_argument("--safe-gif", default="/raid/DATA/yyj/yyj/aimodels/data/animation/Green Security Camera.gif")
    ap.add_argument("--alarm-gif", default="/raid/DATA/yyj/yyj/aimodels/data/animation/Sos animation.gif")
    ap.add_argument("--gif-size", type=int, default=160)
    ap.add_argument("--gif-margin", type=int, default=12)

    ap.add_argument("--overlap-threshold", type=float, default=40.0,
                    help="Bbox overlap %% with ROI to count as intruder (default 40)")
    ap.add_argument("--polygon-alpha", type=float, default=0.15)
    ap.add_argument("--alarm-hold-sec", type=float, default=2.0)

    ap.add_argument("--red-overlay-alpha", type=float, default=0.35,
                    help="SOS red overlay intensity 0~1 (default 0.35)")
    args = ap.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    polygon_path = Path(args.polygon_json)
    if not polygon_path.exists():
        raise FileNotFoundError(f"Polygon JSON not found: {polygon_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = args.out_name or f"invasion_sam3_{video_path.stem}.mp4"
    out_path = out_dir / out_name

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    contours_roi = _load_polygon(str(polygon_path), frame_w=W, frame_h=H)
    roi_mask = _build_roi_mask(contours_roi, w=W, h=H)

    sam3 = Sam3Detector(args.sam3_ckpt, args.sam3_lib, conf_th=args.sam3_conf)

    safe_gif = GifIndicator(args.safe_gif)
    alarm_gif = GifIndicator(args.alarm_gif)

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create VideoWriter: {out_path}")

    alarm_latched = False
    last_alarm_sec = -1e9
    entry_count = 0
    prev_intruder = False
    frame_idx = 0
    last_sam3_result: dict[str, list] = {"person": []}

    print(f"[INFO] Video: {video_path.name} ({W}x{H} @ {fps:.1f}fps, {total_frames} frames)")
    print(f"[INFO] ROI polygons: {len(contours_roi)}")
    print(f"[INFO] Model: SAM3 (every {args.sam3_every} frames, conf >= {args.sam3_conf})")
    print(f"[INFO] Alert level: SOS (red overlay alpha={args.red_overlay_alpha})")
    print(f"[INFO] Output: {out_path}")

    t_start = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t_sec = frame_idx / max(fps, 1e-6)

            if frame_idx % args.sam3_every == 0:
                last_sam3_result = sam3.detect(frame, SAM3_PROMPTS)

            raw_persons = last_sam3_result.get("person", [])
            vehicles = last_sam3_result.get("vehicle", []) + last_sam3_result.get("excavator", [])

            persons = []
            for p in raw_persons:
                in_vehicle = any(_person_inside_vehicle_ratio(p, v) > 0.4 for v in vehicles)
                if not in_vehicle:
                    persons.append(p)

            person_overlaps: list[float] = []
            intruder_count = 0
            has_intruder = False
            for x1, y1, x2, y2, sc in persons:
                ovlp = _bbox_overlap_pct(roi_mask, x1, y1, x2, y2)
                person_overlaps.append(ovlp)
                if ovlp >= args.overlap_threshold:
                    intruder_count += 1
                    has_intruder = True

            if has_intruder and not prev_intruder:
                entry_count += 1
            prev_intruder = has_intruder

            if has_intruder:
                last_alarm_sec = t_sec
                alarm_latched = True

            hold_active = (t_sec - last_alarm_sec) <= args.alarm_hold_sec and last_alarm_sec > -1e8
            if alarm_latched and len(persons) > 0 and not has_intruder and not hold_active:
                alarm_latched = False

            alarm_on = has_intruder or alarm_latched or hold_active

            # SOS 판정: 침입자 있으면 ON, 검출 공백이면 유지, 초록 bbox 보이면 OFF
            sos_active = has_intruder or (alarm_latched and len(persons) == 0)

            # --- Visualize ---
            viz = frame.copy()

            # SOS: 빨간 오버레이 (침입자 or 검출 공백 시 유지, 초록 bbox 보이면 해제)
            if sos_active:
                red_alpha = max(0.0, min(1.0, args.red_overlay_alpha))
                red_layer = np.zeros_like(viz)
                red_layer[:] = (0, 0, 255)
                viz = cv2.addWeighted(red_layer, red_alpha, viz, 1.0 - red_alpha, 0)

            overlay_img = viz.copy()
            roi_color = (0, 0, 255)
            for c in contours_roi:
                cv2.fillPoly(overlay_img, [c], roi_color)
            border_color = (0, 0, 255)
            for c in contours_roi:
                cv2.polylines(overlay_img, [c], True, border_color, 2, cv2.LINE_AA)
            alpha_val = float(np.clip(args.polygon_alpha, 0.0, 1.0))
            cv2.addWeighted(overlay_img, alpha_val, viz, 1.0 - alpha_val, 0.0, dst=viz)

            for i, (x1, y1, x2, y2, sc) in enumerate(persons):
                is_intruder = person_overlaps[i] >= args.overlap_threshold
                color = (0, 0, 255) if is_intruder else (0, 255, 0)
                cv2.rectangle(viz, (x1, y1), (x2, y2), color, 2)

            viz[0:55, :] = 0
            viz[H - 55:, :] = 0

            status_txt = "SOS - FALL DANGER" if sos_active else "SAFE"
            viz = _draw_status_card(
                viz, status=status_txt,
                person_count=len(persons),
                intruder_count=intruder_count,
                entry_count=entry_count,
            )

            gif = (alarm_gif if sos_active else safe_gif).render(t_sec, args.gif_size)
            if gif is not None:
                _overlay_bgra(viz, gif, args.gif_margin, H - args.gif_size - args.gif_margin - 55)

            writer.write(viz)
            frame_idx += 1

            if frame_idx % 24 == 0:
                state = "SOS" if sos_active else "OK"
                print(f"  [{frame_idx:4d}/{total_frames}] t={t_sec:.1f}s  persons={len(persons)}  "
                      f"intruders={intruder_count}  entries={entry_count}  {state}")

    finally:
        cap.release()
        writer.release()

    elapsed = time.time() - t_start
    _reencode_h264(out_path, fps)
    print(f"\n[DONE] {out_path}  ({frame_idx} frames, {elapsed:.0f}s, {entry_count} total entries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
