"""
Illegal parking indicator (standalone).

Logic:
- Detect vehicles with YOLO (yolov12l.pt)
- Track vehicles with ByteTracker (track_id)
- For each track inside ROI:
  - compute speed of reference point (default: center) in px/sec
  - accumulate still time if speed <= threshold
  - if still >= dwell_seconds => illegal
- When illegal:
  - bottom-left: Alert.gif animation
  - hold alarm for alarm_hold_seconds
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


DEFAULT_WEIGHTS = "/workspace/models/yolov12l.pt"
DEFAULT_VIDEO = "/root/xaiva/video/grok-video-6bc4e4ee-ac42-4276-b2f2-2f097c38df7b.mp4"
DEFAULT_POLYGON_JSON = "/workspace/output_seg/points_20260303_102637.json"
DEFAULT_ALERT_GIF = "/workspace/video/animation/Alert.gif"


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


def _load_polygon_scaled(json_path: str, *, frame_w: int, frame_h: int) -> np.ndarray:
    p = Path(_maybe_remap_root_xaiva_to_workspace(json_path))
    data = json.loads(p.read_text(encoding="utf-8"))
    pts = None
    polys = data.get("polygons")
    if isinstance(polys, list) and polys and isinstance(polys[0], dict):
        pts = polys[0].get("points")
    if pts is None:
        pts = data.get("points_used")
    if not isinstance(pts, list) or len(pts) < 3:
        raise ValueError("Polygon needs >=3 points")

    img_size = data.get("image_size")
    if isinstance(img_size, list) and len(img_size) == 2:
        src_w, src_h = int(img_size[0]), int(img_size[1])
    else:
        src_w, src_h = frame_w, frame_h
    sx = float(frame_w) / float(src_w) if src_w else 1.0
    sy = float(frame_h) / float(src_h) if src_h else 1.0
    a = np.array(pts, dtype=np.float32).reshape((-1, 2))
    a[:, 0] *= sx
    a[:, 1] *= sy
    return a.astype(np.int32).reshape((-1, 1, 2))


def _center_xyxy(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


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
        from PIL import Image, ImageSequence  # pillow required

        self.gif_path = Path(_maybe_remap_root_xaiva_to_workspace(gif_path))
        if not self.gif_path.exists():
            raise FileNotFoundError(self.gif_path)
        self.fps = float(fps)
        frames: list[np.ndarray] = []
        with Image.open(self.gif_path) as im:
            for f in ImageSequence.Iterator(im):
                rgba = np.array(f.convert("RGBA"))
                bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
                frames.append(bgra)
        if not frames:
            raise RuntimeError("Failed to read gif frames")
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


def _draw_illegal_parking_card(
    bgr: np.ndarray,
    *,
    violation_count: int,
    status_txt: str,
) -> np.ndarray:
    """
    Top-left card panel:
    - Violation vehicles (count of violating vehicles)
    - Status: NORMAL | ILLEGAL PARKING
    """
    status_u = str(status_txt).strip().upper()
    is_alarm = status_u != "NORMAL"
    if is_alarm:
        accent_rgba = (255, 90, 90, 255)
        accent_bgr = (0, 0, 255)
    else:
        accent_rgba = (160, 220, 160, 255)
        accent_bgr = (0, 255, 0)

    try:
        from PIL import Image, ImageDraw, ImageFont

        h, w = bgr.shape[:2]
        base = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        fp = _get_font_paths()
        try:
            font_title = ImageFont.truetype(fp["title"], 28)
            font_label = ImageFont.truetype(fp["label"], 23)
            font_value = ImageFont.truetype(fp["value"], 32)
        except Exception:
            font_title = ImageFont.load_default()
            font_label = ImageFont.load_default()
            font_value = ImageFont.load_default()

        card_w = 410
        card_x = 15
        card_y = 15
        pad_x = 14
        pad_y = 11
        row_gap = 9
        bg_color = (25, 35, 40, 170)
        radius = 9

        def _text_size(txt: str, fnt) -> tuple[int, int]:
            try:
                b = draw.textbbox((0, 0), txt, font=fnt)
                return int(b[2] - b[0]), int(b[3] - b[1])
            except Exception:
                return (len(txt) * 10, 20)

        title = "PARKING STATUS"
        _, title_h = _text_size(title, font_title)
        _, r1_h = _text_size("Violation vehicles:", font_label)
        v1_w, v1_h = _text_size(str(int(violation_count)), font_value)
        _, r2_h = _text_size("Status:", font_label)
        v2_txt = status_u
        v2_w, v2_h = _text_size(v2_txt, font_value)

        divider_gap_top = 7
        divider_gap_bottom = 9
        card_h = (
            pad_y
            + title_h
            + divider_gap_top
            + 2
            + divider_gap_bottom
            + max(r1_h, v1_h)
            + row_gap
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
        draw.line((x0 + 10, div_y, x1 - 10, div_y), fill=(255, 255, 255, 180), width=2)

        r1_y0 = div_y + divider_gap_bottom
        draw.text((x0 + pad_x, r1_y0), "Violation vehicles:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v1_w, r1_y0 - 4), f"{int(violation_count)}", font=font_value, fill=(255, 255, 255, 255))

        r2_y0 = r1_y0 + max(r1_h, v1_h) + row_gap
        draw.text((x0 + pad_x, r2_y0), "Status:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v2_w, r2_y0 - 4), v2_txt, font=font_value, fill=accent_rgba)

        out = Image.alpha_composite(base, overlay).convert("RGB")
        return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
    except Exception:
        out = bgr.copy()
        cv2.rectangle(out, (10, 10), (420, 115), (25, 35, 40), -1)
        fs = 0.6
        cv2.putText(out, "PARKING STATUS", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, fs, (230, 230, 230), 2)
        cv2.putText(out, f"Violation vehicles: {int(violation_count)}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1)
        cv2.putText(out, f"Status: {status_u}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, fs, accent_bgr, 1)
        return out


@dataclass
class TrackState:
    inside: bool = False
    still_sec: float = 0.0
    last_t: float = 0.0
    last_x: float = 0.0
    last_y: float = 0.0
    last_illegal_t: float = -1e9


def main() -> int:
    ap = argparse.ArgumentParser(description="Illegal parking (ROI + stop) indicator")
    ap.add_argument("--weights", type=str, default=DEFAULT_WEIGHTS)
    ap.add_argument("--video", type=str, default=DEFAULT_VIDEO)
    ap.add_argument("--polygon-json", type=str, default=DEFAULT_POLYGON_JSON)
    ap.add_argument("--alert-gif", type=str, default=DEFAULT_ALERT_GIF)
    ap.add_argument("--output-dir", type=str, default="")
    ap.add_argument("--end-seconds", type=float, default=15.0, help="Process video only up to this time (seconds). Set 0 to disable.")

    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--classes", type=str, default="2,3,5,7")

    ap.add_argument("--dwell-seconds", type=float, default=5.0)
    ap.add_argument("--stop-speed-thresh-px-per-sec", type=float, default=60.0)
    ap.add_argument("--alarm-hold-seconds", type=float, default=3.0)
    ap.add_argument("--gif-size", type=int, default=144)
    ap.add_argument("--gif-margin", type=int, default=15)
    ap.add_argument("--gif-fps", type=float, default=25.0)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    weights = Path(_maybe_remap_root_xaiva_to_workspace(args.weights))
    video = Path(_maybe_remap_root_xaiva_to_workspace(args.video))
    if not weights.exists():
        raise FileNotFoundError(weights)
    if not video.exists():
        raise FileNotFoundError(video)

    out_dir = Path(_maybe_remap_root_xaiva_to_workspace(args.output_dir)) if args.output_dir else None
    if out_dir is None:
        out_dir = Path("/workspace/output") / f"illegal_parking_{video.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "output_video.mp4"

    YOLO = _import_ultralytics_yolo()
    model = YOLO(str(weights))

    sys.path.insert(0, "/workspace/XIITotalEngine/model_manager/interfaces")
    from CLOUD.A_ByteTracker.tracker_module import create_tracker  # type: ignore

    tracker = create_tracker(
        track_high_thresh=0.5,
        track_low_thresh=0.3,
        new_track_thresh=0.5,
        track_buffer=30,
        match_thresh=0.8,
        fuse_score=True,
        persist=True,
    )

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    poly = _load_polygon_scaled(args.polygon_json, frame_w=W, frame_h=H)
    gif = GifIndicator(args.alert_gif, fps=float(args.gif_fps))

    cls = [int(x.strip()) for x in str(args.classes).split(",") if x.strip()]
    states: dict[int, TrackState] = {}

    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            t_sec = float(frame_idx) / float(fps if fps > 1e-6 else 30.0)
            if float(args.end_seconds) > 0 and t_sec > float(args.end_seconds):
                break

            results = model.predict(source=frame, imgsz=args.imgsz, conf=args.conf, iou=args.iou, classes=cls or None, verbose=False)
            det_rows: list[list[float]] = []
            if results:
                r0 = results[0]
                boxes = getattr(r0, "boxes", None)
                if boxes is not None and getattr(boxes, "xyxy", None) is not None:
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy() if getattr(boxes, "conf", None) is not None else None
                    clses = boxes.cls.cpu().numpy() if getattr(boxes, "cls", None) is not None else None
                    for i, (x1, y1, x2, y2) in enumerate(xyxy):
                        confv = float(confs[i]) if confs is not None and i < len(confs) else 0.0
                        clsv = float(clses[i]) if clses is not None and i < len(clses) else 0.0
                        det_rows.append([float(x1), float(y1), float(x2), float(y2), confv, clsv])

            det_arr = np.asarray(det_rows, dtype=np.float32) if det_rows else np.empty((0, 6), dtype=np.float32)
            trk_out = tracker.update(det_arr)
            trk_arr = trk_out[0] if isinstance(trk_out, tuple) else trk_out
            trk_arr_np = np.asarray(trk_arr, dtype=np.float32) if trk_arr is not None else np.empty((0, 7), dtype=np.float32)

            viz = frame.copy()
            overlay = viz.copy()
            cv2.fillPoly(overlay, [poly], (0, 0, 255))
            cv2.addWeighted(overlay, 0.20, viz, 0.80, 0.0, dst=viz)

            alarm_on = False
            active_ids: set[int] = set()
            inside_ids: set[int] = set()
            violating_ids: set[int] = set()
            for row in trk_arr_np.reshape((-1, trk_arr_np.shape[-1])) if trk_arr_np.size else []:
                if row.shape[0] < 7:
                    continue
                x1, y1, x2, y2, _conf, _cls, tid = row[:7]
                tid_i = int(tid)
                active_ids.add(tid_i)
                cx, cy = _center_xyxy(float(x1), float(y1), float(x2), float(y2))
                inside = cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) >= 0
                if inside:
                    inside_ids.add(tid_i)

                st = states.get(tid_i)
                if st is None:
                    st = TrackState(inside=False, still_sec=0.0, last_t=t_sec, last_x=cx, last_y=cy)
                    states[tid_i] = st

                dt = max(1e-6, t_sec - st.last_t)
                speed = (((cx - st.last_x) ** 2 + (cy - st.last_y) ** 2) ** 0.5) / dt
                st.last_t = t_sec
                st.last_x, st.last_y = cx, cy

                if inside:
                    if speed <= float(args.stop_speed_thresh_px_per_sec):
                        st.still_sec += dt
                    else:
                        st.still_sec = 0.0
                else:
                    st.still_sec = 0.0

                illegal = inside and st.still_sec >= float(args.dwell_seconds)
                if illegal:
                    st.last_illegal_t = t_sec

                if (t_sec - st.last_illegal_t) <= float(args.alarm_hold_seconds):
                    alarm_on = True
                    violating_ids.add(tid_i)

                col = (0, 0, 255) if tid_i in violating_ids else (0, 255, 0)
                cv2.rectangle(viz, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                # bbox only (no tracking text)
                if args.debug and frame_idx % 60 == 0:
                    print(f"[DBG] t={t_sec:.2f} id={tid_i} inside={inside} speed={speed:.1f} still={st.still_sec:.2f} illegal={illegal}")

            # cleanup
            for tid_i in list(states.keys()):
                if tid_i not in active_ids and (t_sec - states[tid_i].last_t) > 3.0:
                    del states[tid_i]

            # Card panel (top-right): count vehicles inside ROI + status
            status_txt = "ILLEGAL PARKING" if alarm_on else "NORMAL"
            viz = _draw_illegal_parking_card(viz, violation_count=len(violating_ids), status_txt=status_txt)

            if alarm_on:
                icon = gif.render(t_seconds=t_sec, size=int(args.gif_size))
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


