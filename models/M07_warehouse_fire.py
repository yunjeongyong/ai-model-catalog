#!/usr/bin/env python3
"""
KISA fire detection indicator (restored).

Original request:
- Model: /workspace/XIITotalEngine/engines/kisa_fire_b16.engine
- Video:  /root/xaiva/video/8272477-uhd_4096_2160_25fps.mp4
- Before fire: bottom-left Green Security Camera.gif
- After fire:  bottom-left Sos animation.gif
- Also draw fire detection bboxes

This script runs the TensorRT engine directly (XIITotalEngine-style TRT inference),
because this `.engine` is not guaranteed to be an Ultralytics-exported YOLO TensorRT engine.

Updated logic (to match XIITotalEngine E_Fire style):
- Windowed / time-accumulated detection (1-second slots)
  - window_size_seconds = limit_time_fire_s * 2 (min 2)
  - min_detection_slots = limit_time_fire_s (min 1)
- Only detections with confidence >= fire_conf_thresh count toward the window
- Optional bbox-change filtering (to suppress nearly-unchanged boxes across recent slots)
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

DEFAULT_ENGINE = "/workspace/XIITotalEngine/engines/kisa_fire_b16.engine"
DEFAULT_VIDEO = "/root/xaiva/video/7593144-uhd_4096_1974_30fps.mp4"

DEFAULT_SAFE_GIF = "/workspace/video/animation/Green Security Camera.gif"
DEFAULT_ALARM_GIF = "/workspace/video/animation/Sos animation.gif"


def _maybe_remap_root_xaiva_to_workspace(p: str) -> str:
    if p.startswith("/root/xaiva/"):
        return "/workspace/" + p[len("/root/xaiva/") :]
    if p.startswith("/xaiva/"):
        return "/workspace/" + p[len("/xaiva/") :]
    return p


def _import_ultralytics_yolo():
    try:
        from ultralytics import YOLO  # type: ignore

        return YOLO
    except Exception:
        sys.path.insert(0, "/workspace/XIITotalEngine/model_manager/3rdparty/ultralytics")
        from ultralytics import YOLO  # type: ignore

        return YOLO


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


def _get_font_paths() -> dict[str, str]:
    candidates = [Path.cwd(), Path("/workspace"), Path("/workspace/XIITotalEngine")]
    for d in candidates:
        a = d / "Inter-SemiBold.ttf"
        b = d / "Inter-Regular.ttf"
        c = d / "Inter-Medium.ttf"
        if a.exists() and b.exists() and c.exists():
            return {"title": str(a), "label": str(b), "value": str(c)}
    dejavu = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return {"title": dejavu, "label": dejavu, "value": dejavu}


def _draw_fire_card(
    bgr: np.ndarray,
    *,
    status_txt: str,
) -> np.ndarray:
    """
    Top-left status card:
    - Status: SAFE | FIRE DETECTED
    """
    status_u = str(status_txt).strip().upper()
    is_alarm = status_u != "SAFE"
    accent_rgba = (255, 120, 80, 255) if is_alarm else (160, 220, 160, 255)  # RGBA
    accent_bgr = (0, 0, 255) if is_alarm else (0, 255, 0)

    try:
        from PIL import Image, ImageDraw, ImageFont  # pillow required

        h, w = bgr.shape[:2]
        base = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        fp = _get_font_paths()
        try:
            # Slightly smaller UI (user request)
            font_title = ImageFont.truetype(fp["title"], 44)
            font_label = ImageFont.truetype(fp["label"], 36)
            font_value = ImageFont.truetype(fp["value"], 48)
        except Exception:
            font_title = ImageFont.load_default()
            font_label = ImageFont.load_default()
            font_value = ImageFont.load_default()

        card_w = 720
        card_x = 30
        card_y = 30
        pad_x = 28
        pad_y = 22
        row_gap = 18
        bg_color = (25, 35, 40, 170)
        radius = 18

        def _text_size(txt: str, fnt) -> tuple[int, int]:
            try:
                b = draw.textbbox((0, 0), txt, font=fnt)
                return int(b[2] - b[0]), int(b[3] - b[1])
            except Exception:
                return (len(txt) * 10, 20)

        title = "FIRE STATUS"
        _, title_h = _text_size(title, font_title)
        _, r2_h = _text_size("Status:", font_label)
        v2_txt = status_u
        v2_w, v2_h = _text_size(v2_txt, font_value)

        divider_gap_top = 14
        divider_gap_bottom = 18
        card_h = (
            pad_y
            + title_h
            + divider_gap_top
            + 2
            + divider_gap_bottom
            + max(r2_h, v2_h)
            + pad_y
        )

        x0, y0 = card_x, card_y
        x1, y1 = card_x + card_w, card_y + card_h
        try:
            draw.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=bg_color)
        except Exception:
            draw.rectangle((x0, y0, x1, y1), fill=bg_color)

        draw.text((x0 + pad_x, y0 + pad_y), title, font=font_title, fill=(230, 230, 230, 255))
        div_y = y0 + pad_y + title_h + divider_gap_top
        draw.line((x0 + 20, div_y, x1 - 20, div_y), fill=(255, 255, 255, 180), width=2)

        r2_y0 = div_y + divider_gap_bottom
        draw.text((x0 + pad_x, r2_y0), "Status:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v2_w, r2_y0 - 4), v2_txt, font=font_value, fill=accent_rgba)

        out = Image.alpha_composite(base, overlay).convert("RGB")
        return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
    except Exception:
        out = bgr.copy()
        cv2.rectangle(out, (20, 20), (720, 170), (25, 35, 40), -1)
        cv2.putText(out, "FIRE STATUS", (40, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (230, 230, 230), 2)
        cv2.putText(out, f"Status: {status_u}", (40, 125), cv2.FONT_HERSHEY_SIMPLEX, 1.0, accent_bgr, 2)
        return out


def _import_rfdetr_fire_trt_infer():
    """
    Import XIITotalEngine's TensorRT inference helper for RF-DETR Fire.
    This avoids Ultralytics AutoBackend assumptions (e.g., TRT binding name 'images').
    """
    try:
        # Preferred: import from repo path
        sys.path.insert(0, "/workspace/XIITotalEngine/samples/event_tests/common")
        from trt_inference import RFDETRFireInference  # type: ignore

        return RFDETRFireInference
    except Exception as e:
        raise RuntimeError(
            "Failed to import XIITotalEngine TensorRT fire inference (RFDETRFireInference).\n"
            "This script requires TensorRT + PyTorch CUDA and the XIITotalEngine repo files.\n"
            f"Import error: {e}"
        )


def _calculate_iou(b1: list[float], b2: list[float]) -> float:
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    a1 = max(0.0, (b1[2] - b1[0])) * max(0.0, (b1[3] - b1[1]))
    a2 = max(0.0, (b2[2] - b2[0])) * max(0.0, (b2[3] - b2[1]))
    union = a1 + a2 - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


def _calculate_bbox_change(b1: list[float], b2: list[float], frame_w: int, frame_h: int) -> float:
    """
    Match XIITotalEngine E_Fire implementation:
    change = (pos_change + size_change) * 10
    """
    cx1, cy1 = (b1[0] + b1[2]) / 2.0, (b1[1] + b1[3]) / 2.0
    cx2, cy2 = (b2[0] + b2[2]) / 2.0, (b2[1] + b2[3]) / 2.0
    w1, h1 = (b1[2] - b1[0]), (b1[3] - b1[1])
    w2, h2 = (b2[2] - b2[0]), (b2[3] - b2[1])
    diag = float((frame_w**2 + frame_h**2) ** 0.5)
    pos_change = float((((cx2 - cx1) ** 2 + (cy2 - cy1) ** 2) ** 0.5) / diag) if diag > 0 else 0.0
    area1 = float(max(0.0, w1) * max(0.0, h1))
    area2 = float(max(0.0, w2) * max(0.0, h2))
    side1 = area1**0.5
    side2 = area2**0.5
    size_change = float(abs(side2 - side1) / diag) if diag > 0 else (1.0 if area2 > 0 else 0.0)
    return float((pos_change + size_change) * 10.0)


def _filter_unchanged_detections(
    current: list[dict],
    prev_slots: list[list[dict]],
    frame_w: int,
    frame_h: int,
    *,
    bbox_change_threshold: float,
) -> list[dict]:
    """
    Filter out detections whose bbox change is below threshold compared to best IoU match
    in recent slots (E_Fire style).
    """
    # If disabled (<= 0), keep all detections.
    if float(bbox_change_threshold) <= 0.0:
        return current

    prev = [d for slot in prev_slots for d in slot]
    if not prev or not current:
        return current

    kept: list[dict] = []
    for cur in current:
        cb = cur.get("bbox", [0, 0, 0, 0])
        if not isinstance(cb, list) or len(cb) < 4:
            kept.append(cur)
            continue

        best_iou = 0.0
        best_prev_bbox: list[float] | None = None
        for p in prev:
            pb = p.get("bbox", [0, 0, 0, 0])
            if not isinstance(pb, list) or len(pb) < 4:
                continue
            iou = _calculate_iou(cb, pb)
            if iou > best_iou:
                best_iou = iou
                best_prev_bbox = pb

        if best_prev_bbox is None or best_iou == 0.0:
            kept.append(cur)
            continue

        change = _calculate_bbox_change(best_prev_bbox, cb, frame_w, frame_h)
        if change >= bbox_change_threshold:
            kept.append(cur)
        # else: filtered out

    return kept


def main() -> int:
    ap = argparse.ArgumentParser(description="KISA fire video with safe/alarm GIF indicator")
    ap.add_argument("--engine", type=str, default=DEFAULT_ENGINE)
    ap.add_argument("--video", type=str, default=DEFAULT_VIDEO)
    ap.add_argument("--output-dir", type=str, default="")

    ap.add_argument("--safe-gif", type=str, default=DEFAULT_SAFE_GIF)
    ap.add_argument("--alarm-gif", type=str, default=DEFAULT_ALARM_GIF)
    ap.add_argument("--gif-size", type=int, default=240)
    ap.add_argument("--gif-margin", type=int, default=15)
    ap.add_argument("--gif-fps", type=float, default=25.0)
    ap.add_argument(
        "--status-hold-seconds",
        type=float,
        default=5.0,
        help="Keep 'FIRE DETECTED' status for this long after alarm condition becomes false (seconds)",
    )

    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.5, help="YOLO inference confidence threshold")
    ap.add_argument("--iou", type=float, default=0.45)
    # E_Fire style (time window / confidence threshold)
    ap.add_argument("--limit-time-fire-s", type=float, default=2.0, help="Seconds required (N) within a 2N window")
    ap.add_argument("--fire-conf-thresh", type=float, default=0.15, help="Detection confidence threshold for counting")
    ap.add_argument("--bbox-change-thresh", type=float, default=0.0, help="BBox change threshold (0 disables filtering)")
    ap.add_argument("--bbox-compare-slot-offset", type=int, default=3, help="Compare with up to N previous 1s slots")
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
        out_dir = Path("/workspace/output") / f"kisa_fire_{video.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "output_video.mp4"

    RFDETRFireInference = _import_rfdetr_fire_trt_infer()
    # Use a low threshold for visualization; the alarm window uses --fire-conf-thresh separately.
    fire_model = RFDETRFireInference(
        engine_path=str(engine),
        conf_thresh=float(args.conf),
        input_size=(560, 560),
    )

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    safe_gif = GifIndicator(args.safe_gif, fps=float(args.gif_fps))
    alarm_gif = GifIndicator(args.alarm_gif, fps=float(args.gif_fps))

    # E_Fire style 1-second detection window
    limit_time = float(args.limit_time_fire_s)
    window_size = max(2, int(limit_time * 2))
    min_detections = max(1, int(limit_time))
    # each slot stores list of detections (dict with bbox/conf)
    # We maintain a 1-second "current slot" and update it if ANY frame within that second
    # contains a valid detection (E_Fire style). This avoids missing detections due to
    # sampling only one frame per second.
    slots: deque[list[dict]] = deque(maxlen=window_size)
    last_slot_sec: int | None = None  # current second bucket
    last_debug_print_sec: int | None = None

    frame_idx = 0
    last_fire_status_t = -1e9
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            t_sec = float(frame_idx) / float(fps if fps > 1e-6 else 30.0)
            sec_bucket = int(t_sec)

            # gather current frame detections
            cur_dets: list[dict] = []

            viz = frame.copy()
            try:
                dets = fire_model(frame)  # List[Dict]: bbox/class_name/confidence
            except Exception as e:
                raise RuntimeError(f"TensorRT fire inference failed: {e}")

            for d in dets or []:
                bbox = d.get("bbox", None)
                conf = float(d.get("confidence", 0.0))
                cls_name = str(d.get("class_name", "fire"))
                cls_id = int(d.get("class_id", 0)) if str(d.get("class_id", "")).isdigit() else int(d.get("class_id", 0) or 0)
                if not isinstance(bbox, list) or len(bbox) < 4:
                    continue
                x1, y1, x2, y2 = bbox[:4]
                cur_dets.append({"bbox": [float(x1), float(y1), float(x2), float(y2)], "confidence": conf, "class_id": cls_id, "class_name": cls_name})
                # Draw bbox only (no label/conf text), and make it thicker for visibility.
                cv2.rectangle(viz, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 4)

            # Start a new 1-second slot when the second changes.
            # Before switching, optionally print the finalized status of the previous second slot.
            if last_slot_sec is None:
                slots.append([])  # placeholder for this second; will be updated if any valid det occurs
                last_slot_sec = sec_bucket
                last_debug_print_sec = None
            elif sec_bucket != last_slot_sec:
                if args.debug:
                    # Previous slot is the last element in slots (it represents last_slot_sec)
                    prev_present = 1 if (len(slots) > 0 and len(slots[-1]) > 0) else 0
                    prev_hits = sum(1 for s in slots if len(s) > 0)
                    prev_alarm_on = prev_hits >= int(min_detections) and len(slots) >= min(2, window_size)
                    print(
                        f"[WIN] t={t_sec:.2f}s slot={last_slot_sec} present={prev_present} hits={prev_hits}/{len(slots)} "
                        f"alarm_on={1 if prev_alarm_on else 0} (need>={min_detections} in window={window_size})",
                        flush=True,
                    )

                slots.append([])  # placeholder for the new second
                last_slot_sec = sec_bucket
                last_debug_print_sec = None

            # prepare previous slots for bbox-change filtering (up to N previous slots), excluding current slot
            prev_slots_all = list(slots)[:-1] if len(slots) >= 2 else []
            prev_slots = prev_slots_all[-int(max(0, int(args.bbox_compare_slot_offset))) :] if prev_slots_all else []

            # validity filter by confidence threshold (for counting toward alarm window)
            valid = [d for d in cur_dets if float(d.get("confidence", 0.0)) >= float(args.fire_conf_thresh)]

            # bbox-change filter
            valid2 = _filter_unchanged_detections(
                valid,
                prev_slots,
                W,
                H,
                bbox_change_threshold=float(args.bbox_change_thresh),
            )

            # If ANY frame within the current second has a valid detection, mark the slot as present.
            if valid2:
                slots[-1] = valid2

            # (debug printing moved to the second-boundary switch above)

            # Fire condition: at least min_detections slots contain >=1 valid detection
            hits = sum(1 for s in slots if len(s) > 0)
            fire_condition = hits >= int(min_detections) and len(slots) >= min(2, window_size)
            alarm_on = bool(fire_condition)

            # Top-left card
            if alarm_on:
                last_fire_status_t = t_sec
            status_on = alarm_on or ((t_sec - last_fire_status_t) <= float(args.status_hold_seconds) and last_fire_status_t > -1e8)
            viz = _draw_fire_card(viz, status_txt=("FIRE DETECTED" if status_on else "SAFE"))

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


