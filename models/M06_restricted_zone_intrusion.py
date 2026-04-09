#!/usr/bin/env python3
"""
Intrusion (E_Invasion) indicator (standalone).

What this script does:
- Person detection: RF-DETR TensorRT engine (rfdetr_person_safety.engine)
- Tracking: ByteTracker (track_id)
- Intrusion logic: XIITotalEngine CLOUD/E_Invasion/InvasionEventProcessor
  - Uses bbox "foot point" (bottom-center) to check point-in-polygon (ray-casting)
  - Requires a minimum valid tracking duration before first invasion (default 1.0s, time_stamp based)
  - Supports periodic alerts while staying inside (limit_time_invasion_s, time_stamp based)

Inputs (defaults):
- Video:   /root/xaiva/video/intrusion_climb-over-fence_rgb_0033_cctv4.mp4
- Polygon: /root/xaiva/output_seg/points_20260130_171502.json
- Engine:  /workspace/XIITotalEngine/engines/rfdetr_person_safety.engine

Output:
- /workspace/output/invasion_<video_stem>/output_video.mp4
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

DEFAULT_ENGINE = "/workspace/XIITotalEngine/engines/rfdetr_person_safety.engine"
DEFAULT_VIDEO = "/workspace/video/intrusion_climb-over-fence_rgb_0033_cctv4.mp4"
DEFAULT_POLYGON_JSON = "/workspace/output_seg/points_20260130_171502.json"
DEFAULT_SAFE_GIF = "/workspace/video/animation/Green Security Camera.gif"
DEFAULT_ALARM_GIF = "/workspace/video/animation/Alert.gif"


def _maybe_remap_root_xaiva_to_workspace(p: str) -> str:
    # Keep compatibility with Docker volume mount /root/xaiva -> /workspace
    if p.startswith("/root/xaiva/"):
        return "/workspace/" + p[len("/root/xaiva/") :]
    if p.startswith("/xaiva/"):
        return "/workspace/" + p[len("/xaiva/") :]
    return p


def _load_polygon_relative_lists(json_path: str, *, frame_w: int, frame_h: int) -> List[List[float]]:
    """
    Convert our point-selector JSON to the zone_list format expected by InvasionZoneUtil:
      zone_list: [[x1_rel, y1_rel, x2_rel, y2_rel, ...], ...]  where each value is in [0, 1]
    """
    p = Path(_maybe_remap_root_xaiva_to_workspace(json_path))
    data = json.loads(p.read_text(encoding="utf-8"))

    # Prefer polygons[*].points if present; fall back to points_used.
    pts_list: List[List[List[float]]] = []
    polys = data.get("polygons")
    if isinstance(polys, list) and polys:
        for poly in polys:
            if isinstance(poly, dict) and isinstance(poly.get("points"), list):
                pts = poly.get("points")
                if isinstance(pts, list) and len(pts) >= 3:
                    pts_list.append(pts)
    if not pts_list:
        pts = data.get("points_used")
        if isinstance(pts, list) and len(pts) >= 3:
            pts_list = [pts]

    if not pts_list:
        raise ValueError(f"Polygon JSON has no valid points: {p}")

    img_size = data.get("image_size")
    if isinstance(img_size, list) and len(img_size) == 2:
        src_w, src_h = int(img_size[0]), int(img_size[1])
    else:
        src_w, src_h = int(frame_w), int(frame_h)
    if src_w <= 0 or src_h <= 0:
        src_w, src_h = int(frame_w), int(frame_h)

    zones: List[List[float]] = []
    for pts in pts_list:
        rel: List[float] = []
        for xy in pts:
            if not isinstance(xy, list) or len(xy) < 2:
                continue
            x, y = float(xy[0]), float(xy[1])
            xr = x / float(src_w)
            yr = y / float(src_h)
            # clamp
            xr = float(min(1.0, max(0.0, xr)))
            yr = float(min(1.0, max(0.0, yr)))
            rel.extend([xr, yr])
        if len(rel) >= 6:
            zones.append(rel)
    if not zones:
        raise ValueError(f"Polygon JSON produced empty zone_list after conversion: {p}")
    return zones


def _zone_rel_to_contour(rel_coords: List[float], *, frame_w: int, frame_h: int) -> np.ndarray:
    a = np.array(rel_coords, dtype=np.float32).reshape((-1, 2))
    a[:, 0] *= float(frame_w)
    a[:, 1] *= float(frame_h)
    return a.astype(np.int32).reshape((-1, 1, 2))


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


def _draw_invasion_card(
    bgr: np.ndarray,
    *,
    status_txt: str,
) -> np.ndarray:
    """
    Draw a top-left status card. Shows only Status row (SAFE / INTRUSION DETECTED).
    """
    status_u = str(status_txt).strip().upper()
    is_alarm = status_u != "SAFE"
    accent_rgba = (255, 90, 90, 255) if is_alarm else (160, 220, 160, 255)
    accent_bgr = (0, 0, 255) if is_alarm else (0, 255, 0)

    try:
        from PIL import Image, ImageDraw, ImageFont

        h, w = bgr.shape[:2]
        base = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        fp = _get_font_paths()
        try:
            font_title = ImageFont.truetype(fp["title"], 40)
            font_label = ImageFont.truetype(fp["label"], 34)
            font_value = ImageFont.truetype(fp["value"], 36)
        except Exception:
            font_title = ImageFont.load_default()
            font_label = ImageFont.load_default()
            font_value = ImageFont.load_default()

        card_w = 640
        card_x = 30
        card_y = 30
        pad_x = 28
        pad_y = 22
        bg_color = (25, 35, 40, 170)
        radius = 18

        def _text_size(txt: str, fnt) -> tuple[int, int]:
            try:
                b = draw.textbbox((0, 0), txt, font=fnt)
                return int(b[2] - b[0]), int(b[3] - b[1])
            except Exception:
                return (len(txt) * 10, 20)

        title = "INTRUSION STATUS"
        _, title_h = _text_size(title, font_title)
        _, r_h = _text_size("Status:", font_label)
        v_txt = status_u
        v_w, v_h = _text_size(v_txt, font_value)

        divider_gap_top = 14
        divider_gap_bottom = 18
        card_h = (
            pad_y
            + title_h
            + divider_gap_top
            + 2
            + divider_gap_bottom
            + max(r_h, v_h)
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

        r_y0 = div_y + divider_gap_bottom
        draw.text((x0 + pad_x, r_y0), "Status:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v_w, r_y0 - 4), v_txt, font=font_value, fill=accent_rgba)

        out = Image.alpha_composite(base, overlay).convert("RGB")
        return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
    except Exception:
        out = bgr.copy()
        cv2.rectangle(out, (20, 20), (560, 120), (25, 35, 40), -1)
        cv2.putText(out, "INTRUSION STATUS", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (230, 230, 230), 2)
        cv2.putText(out, f"Status: {status_u}", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, accent_bgr, 2)
        return out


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
                frames.append(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
        if not frames:
            raise RuntimeError(f"Failed to read gif frames: {self.gif_path}")
        self.frames = frames

    def render(self, t_seconds: float, size: int) -> np.ndarray:
        idx = int((t_seconds * self.fps) % len(self.frames))
        return cv2.resize(self.frames[idx], (int(size), int(size)), interpolation=cv2.INTER_AREA)


def _bottom_center_xyxy(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
    return (0.5 * (x1 + x2), float(y2))


def _point_in_any_contour(contours: list[np.ndarray], x: float, y: float) -> bool:
    for c in contours:
        if cv2.pointPolygonTest(c, (float(x), float(y)), False) >= 0:
            return True
    return False


def _build_roi_mask(contours: list[np.ndarray], *, frame_w: int, frame_h: int) -> np.ndarray:
    """
    Build a binary mask (uint8) for ROI polygons: 255 inside, 0 outside.
    Used for bbox-vs-ROI intersection tests (more robust than point-in-polygon).
    """
    m = np.zeros((int(frame_h), int(frame_w)), dtype=np.uint8)
    if contours:
        cv2.fillPoly(m, contours, 255)
    return m


def _bbox_intersects_roi(mask: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> bool:
    """
    True if bbox region overlaps ROI mask by >= 1 pixel.
    """
    H, W = mask.shape[:2]
    x1i = int(np.clip(int(x1), 0, W - 1))
    y1i = int(np.clip(int(y1), 0, H - 1))
    x2i = int(np.clip(int(x2), 0, W - 1))
    y2i = int(np.clip(int(y2), 0, H - 1))
    if x2i <= x1i or y2i <= y1i:
        return False
    return bool(np.any(mask[y1i:y2i, x1i:x2i] > 0))


def _reencode_h264(src: Path, fps: float) -> None:
    """Re-encode output to H.264 with constant framerate for smooth playback."""
    tmp = src.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(src),
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-r", str(fps),
        "-vsync", "cfr",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(tmp),
    ]
    try:
        subprocess.run(cmd, check=True)
        tmp.replace(src)
        print(f"[OK] Re-encoded to H.264: {src}")
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"[WARN] ffmpeg re-encode failed ({e}); keeping original mp4v output")
        if tmp.exists():
            tmp.unlink()


def _import_rfdetr_person_trt_infer():
    """
    Import XIITotalEngine's TensorRT inference helper for RF-DETR Person Safety.
    """
    try:
        sys.path.insert(0, "/workspace/XIITotalEngine/samples/event_tests/common")
        from trt_inference import RFDETRPersonInference  # type: ignore

        return RFDETRPersonInference
    except Exception as e:
        raise RuntimeError(
            "Failed to import XIITotalEngine TensorRT person inference (RFDETRPersonInference).\n"
            f"Import error: {e}"
        )


def _import_invasion_processor():
    """
    Import XIITotalEngine's InvasionEventProcessor + TrackObjInfo/BBox dataclasses.
    """
    try:
        sys.path.insert(0, "/workspace/XIITotalEngine/model_manager/interfaces")
        from CLOUD.types import BBox, TrackObjInfo  # type: ignore
        from CLOUD.E_Invasion.invasion_event_process import InvasionEventProcessor  # type: ignore

        return BBox, TrackObjInfo, InvasionEventProcessor
    except Exception as e:
        raise RuntimeError(
            "Failed to import XIITotalEngine E_Invasion modules.\n"
            "Ensure /workspace/XIITotalEngine/model_manager/interfaces is available.\n"
            f"Import error: {e}"
        )


def _import_bytetracker_create():
    try:
        sys.path.insert(0, "/workspace/XIITotalEngine/model_manager/interfaces")
        from CLOUD.A_ByteTracker.tracker_module import create_tracker  # type: ignore

        return create_tracker
    except Exception as e:
        raise RuntimeError(f"Failed to import ByteTracker create_tracker: {e}")


@dataclass
class TrackViz:
    track_id: int
    bbox_xyxy: Tuple[float, float, float, float]
    score: float


def main() -> int:
    ap = argparse.ArgumentParser(description="Intrusion indicator (RF-DETR + ByteTracker + E_Invasion logic)")
    ap.add_argument("--engine", type=str, default=DEFAULT_ENGINE)
    ap.add_argument("--video", type=str, default=DEFAULT_VIDEO)
    ap.add_argument("--polygon-json", type=str, default=DEFAULT_POLYGON_JSON)
    ap.add_argument("--output-dir", type=str, default="")

    # Time range
    ap.add_argument("--start-seconds", type=float, default=0.0, help="Start processing from this timestamp (seconds)")

    # GIF indicator (bottom-left)
    ap.add_argument("--safe-gif", type=str, default=DEFAULT_SAFE_GIF)
    ap.add_argument("--alarm-gif", type=str, default=DEFAULT_ALARM_GIF)
    ap.add_argument("--gif-size", type=int, default=240)
    ap.add_argument("--gif-margin", type=int, default=15)
    ap.add_argument("--gif-fps", type=float, default=25.0)
    ap.add_argument(
        "--alarm-hold-seconds",
        type=float,
        default=5.0,
        help="Keep alarm ON at least this long once triggered; alarm won't clear until exit is confirmed",
    )

    # Detection / tracking
    ap.add_argument("--det-conf", type=float, default=0.30, help="RF-DETR person confidence threshold")
    ap.add_argument("--img-input-size", type=int, default=560, help="RF-DETR input size (fixed, keep 560)")

    # E_Invasion knobs (time_stamp based)
    ap.add_argument("--limit-time-invasion-s", type=float, default=2.0, help="Periodic alert interval while staying inside")
    ap.add_argument("--valid-tracking-duration-s", type=float, default=1.0, help="Minimum tracked duration before initial invasion is allowed")

    # Visualization
    ap.add_argument("--polygon-alpha", type=float, default=0.12)
    ap.add_argument("--no-polygon", action="store_true")
    ap.add_argument("--no-boxes", action="store_true")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    engine = Path(_maybe_remap_root_xaiva_to_workspace(args.engine))
    video = Path(_maybe_remap_root_xaiva_to_workspace(args.video))
    polygon_json = Path(_maybe_remap_root_xaiva_to_workspace(args.polygon_json))
    if not engine.exists():
        raise FileNotFoundError(engine)
    if not video.exists():
        raise FileNotFoundError(video)
    if not polygon_json.exists():
        raise FileNotFoundError(polygon_json)

    out_dir = Path(_maybe_remap_root_xaiva_to_workspace(args.output_dir)) if args.output_dir else None
    if out_dir is None:
        out_dir = Path("/workspace/output") / f"invasion_{video.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "output_video.mp4"

    # Logger for XIITotalEngine processors
    logger = logging.getLogger("invasion_indicator")
    logger.setLevel(logging.DEBUG if args.debug else logging.INFO)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setLevel(logging.DEBUG if args.debug else logging.INFO)
        h.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(h)

    # Models / processors
    RFDETRPersonInference = _import_rfdetr_person_trt_infer()
    det = RFDETRPersonInference(
        engine_path=str(engine),
        conf_thresh=float(args.det_conf),
        input_size=(int(args.img_input_size), int(args.img_input_size)),
    )

    create_tracker = _import_bytetracker_create()
    tracker = create_tracker(
        track_high_thresh=0.5,
        track_low_thresh=0.3,
        new_track_thresh=0.5,
        track_buffer=30,
        match_thresh=0.8,
        fuse_score=True,
        persist=True,
    )

    BBox, TrackObjInfo, InvasionEventProcessor = _import_invasion_processor()
    invasion = InvasionEventProcessor(logger)
    invasion.valid_tracking_duration = float(args.valid_tracking_duration_s)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    # Convert polygon JSON to relative coords expected by the invasion logic
    zone_list_rel = _load_polygon_relative_lists(str(polygon_json), frame_w=W, frame_h=H)
    contours = [_zone_rel_to_contour(z, frame_w=W, frame_h=H) for z in zone_list_rel]
    roi_mask = _build_roi_mask(contours, frame_w=W, frame_h=H)

    safe_gif = GifIndicator(args.safe_gif, fps=float(args.gif_fps))
    alarm_gif = GifIndicator(args.alarm_gif, fps=float(args.gif_fps))

    # Seek to start timestamp
    start_seconds = float(args.start_seconds)
    if start_seconds > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_seconds * 1000.0)

    # Alarm latch semantics (ROI-level):
    # - Once intrusion is detected (XIITotalEngine E_Invasion says someone invaded), we latch alarm_on.
    # - If detections disappear, we keep alarm latched (avoid flicker / missed detections).
    # - Alarm clears ONLY when we can confirm "exit": we are still detecting people,
    #   but none of the detected people are inside the ROI anymore.
    # - Additionally, a minimum hold timer exists, but exit-confirm clears immediately.
    alarm_latched = False
    last_alarm_trigger_sec = -1e9
    entry_count = 0
    prev_inside: dict[int, bool] = {}

    frame_idx = 0
    channel_id = "default"
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t_sec = float(frame_idx) / float(fps if fps > 1e-6 else 30.0)
            ts_ms = int(t_sec * 1000.0)  # time_stamp is milliseconds in XIITotalEngine

            # 1) detect persons
            dets = det(frame)  # [{'bbox':[x1,y1,x2,y2], 'confidence':..., 'class_id':0, ...}, ...]
            det_rows: List[List[float]] = []
            for d in dets or []:
                bb = d.get("bbox", None)
                conf = float(d.get("confidence", 0.0))
                if not isinstance(bb, list) or len(bb) < 4:
                    continue
                x1, y1, x2, y2 = map(float, bb[:4])
                det_rows.append([x1, y1, x2, y2, conf, 0.0])

            det_arr = np.asarray(det_rows, dtype=np.float32) if det_rows else np.empty((0, 6), dtype=np.float32)

            # 2) track
            trk_out = tracker.update(det_arr)
            trk_arr = trk_out[0] if isinstance(trk_out, tuple) else trk_out
            trk_arr_np = np.asarray(trk_arr, dtype=np.float32) if trk_arr is not None else np.empty((0, 7), dtype=np.float32)

            # 3) build person_tracking_data for invasion processor
            person_tracking_data: List[Any] = []
            track_viz: List[TrackViz] = []
            for row in trk_arr_np.reshape((-1, trk_arr_np.shape[-1])) if trk_arr_np.size else []:
                if row.shape[0] < 7:
                    continue
                x1, y1, x2, y2, score, cls, tid = row[:7]
                tid_i = int(tid)
                bbox = BBox(x=int(x1), y=int(y1), width=int(max(0.0, x2 - x1)), height=int(max(0.0, y2 - y1)))
                person_tracking_data.append(TrackObjInfo(track_id=tid_i, class_id=int(cls), score=float(score), bbox=bbox, is_detected=True))
                track_viz.append(TrackViz(track_id=tid_i, bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)), score=float(score)))

            # 4) run invasion logic (XIITotalEngine)
            input_data = {
                "channel_id": channel_id,
                "time_stamp": ts_ms,  # ms
                "fps": fps,
                "eframe_number": frame_idx,
                "frame": frame,  # used to infer frame size; okay to pass numpy
                "person_tracking_data": person_tracking_data,
                "zone_list": zone_list_rel,
                "limit_time_invasion_s": float(args.limit_time_invasion_s),
            }
            events = invasion.process_frame(input_data) or []

            # 5) visualization
            viz = frame.copy()
            if not bool(args.no_polygon):
                overlay = viz.copy()
                for c in contours:
                    cv2.fillPoly(overlay, [c], (0, 0, 255))
                    cv2.polylines(overlay, [c], True, (255, 255, 255), 3, cv2.LINE_AA)
                alpha = float(np.clip(args.polygon_alpha, 0.0, 1.0))
                cv2.addWeighted(overlay, alpha, viz, 1.0 - alpha, 0.0, dst=viz)

            # Determine current "intrusion active" state from processor internal state:
            intrusion_active_ids: set[int] = set()
            ch_state = invasion.channel_states.get(channel_id) if hasattr(invasion, "channel_states") else None
            if ch_state is not None:
                for tid_i, info in getattr(ch_state, "tracking_objects", {}).items():
                    if getattr(info, "invaded_zones", None):
                        intrusion_active_ids.add(int(tid_i))

            # NOTE (user request):
            # Trigger intrusion when ANY part of the person bbox overlaps the ROI polygon
            # (e.g., hand/body enters), not only the foot point.
            any_track = len(track_viz) > 0
            any_inside_roi = False
            inside_now: set[int] = set()
            if any_track:
                for tv in track_viz:
                    x1, y1, x2, y2 = tv.bbox_xyxy
                    if _bbox_intersects_roi(roi_mask, float(x1), float(y1), float(x2), float(y2)):
                        inside_now.add(int(tv.track_id))
                any_inside_roi = bool(inside_now)

            # Intrusion condition: either engine invasion logic OR bbox overlap with ROI.
            # We keep engine logic for reference, but the bbox-overlap condition satisfies the user request.
            intrusion_on = bool(intrusion_active_ids) or bool(any_inside_roi)

            # Count entries: outside -> inside transition per track_id
            for tid_i in inside_now:
                was_in = bool(prev_inside.get(int(tid_i), False))
                if not was_in:
                    entry_count += 1
                prev_inside[int(tid_i)] = True
            # Update tracks that are present but not inside
            for tv in track_viz:
                tid_i = int(tv.track_id)
                if tid_i not in inside_now:
                    prev_inside[tid_i] = False

            if intrusion_on:
                last_alarm_trigger_sec = t_sec
                alarm_latched = True

            hold_active = (t_sec - last_alarm_trigger_sec) <= float(args.alarm_hold_seconds) and last_alarm_trigger_sec > -1e8

            # Exit-confirm: unlatch only after hold timer expires AND object is outside ROI
            if alarm_latched and any_track and (not any_inside_roi) and (not intrusion_on) and (not hold_active):
                alarm_latched = False

            alarm_on = bool(intrusion_on or alarm_latched or hold_active)

            status_txt = "INTRUSION DETECTED" if alarm_on else "SAFE"
            viz = _draw_invasion_card(viz, status_txt=status_txt)

            # Bottom-left GIF indicator (safe vs alarm)
            icon = (alarm_gif if alarm_on else safe_gif).render(t_seconds=t_sec, size=int(args.gif_size))
            _overlay_bgra(viz, icon, int(args.gif_margin), int(H - int(args.gif_size) - int(args.gif_margin)))

            if not bool(args.no_boxes):
                for tv in track_viz:
                    x1, y1, x2, y2 = tv.bbox_xyxy
                    col = (0, 0, 255) if alarm_on else (0, 255, 0)
                    cv2.rectangle(viz, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)

            # User request: do not draw any top-center text when alarm is on/off.

            if args.debug and events:
                # Minimal debug log (avoid cluttering the frame)
                for e in events:
                    try:
                        logger.info(f"[INTRUSION-EVENT] t={t_sec:.2f}s track_id={getattr(e, 'track_id', '?')} zone={getattr(e, 'zone_id', '?')} type={getattr(e, 'invasion_type', '?')}")
                    except Exception:
                        pass

            writer.write(viz)
            frame_idx += 1

    finally:
        cap.release()
        writer.release()

    _reencode_h264(out_path, fps)
    print(f"[OK] Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


