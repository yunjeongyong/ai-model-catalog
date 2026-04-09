"""
Jaywalk(무단횡단) indicator (standalone).

This is a standalone runner rebuilt from the latest logic we implemented:
- YOLO detects person + traffic light (COCO 0, 9)
- ByteTracker tracks persons (track_id)
- Crossing act detected by zone transitions:
    sidewalk_a -> road_a -> road_b   (A->B)
    sidewalk_b -> road_b -> road_a   (B->A)
- If traffic light is available:
    - sticky color: once red, keep red until a confident green appears (and vice versa)
    - default rule: red => illegal, green => legal (option: --illegal-on-green)
- If traffic light not available:
    - illegal if crossing act occurs without stepping on crosswalk polygon
- Alarm:
    - bottom-left Alert.gif
    - top-center "Jaywalk"
    - hold for alarm_hold_seconds (default 5s)
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

DEFAULT_WEIGHTS = "/workspace/models/yolov12l.pt"
DEFAULT_VIDEO = "/workspace/video/2020_11_06_12_56_jay_walk_sun_B_2.mp4"

DEFAULT_CROSSWALK_JSON = "/workspace/output_seg/points_20260121_133736.json"
DEFAULT_CROSSWALK_A_JSON = "/workspace/output_seg/points_20260130_222437.json"
DEFAULT_CROSSWALK_B_JSON = "/workspace/output_seg/points_20260130_222537.json"
DEFAULT_SIDEWALK_A_JSON = "/workspace/output_seg/points_20260121_104946.json"
DEFAULT_ROAD_A_JSON = "/workspace/output_seg/points_20260121_105115.json"
DEFAULT_ROAD_B_JSON = "/workspace/output_seg/points_20260121_105243.json"
DEFAULT_SIDEWALK_B_JSON = "/workspace/output_seg/points_20260121_105320.json"

DEFAULT_ALERT_GIF = "/workspace/video/animation/Alert.gif"

COCO_PERSON = 0
COCO_TRAFFIC_LIGHT = 9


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
        raise ValueError(f"Polygon needs >=3 points: {p}")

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


def _point_in_poly(contour: np.ndarray, x: float, y: float) -> bool:
    return cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0


def _center_xyxy(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def _bottom_center_xyxy(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
    return (0.5 * (x1 + x2), float(y2))


def _classify_traffic_light_color(bgr: np.ndarray, xyxy: tuple[int, int, int, int]) -> str:
    x1, y1, x2, y2 = xyxy
    H, W = bgr.shape[:2]
    x1 = max(0, min(W - 1, x1))
    x2 = max(0, min(W, x2))
    y1 = max(0, min(H - 1, y1))
    y2 = max(0, min(H, y2))
    if x2 <= x1 or y2 <= y1:
        return "unknown"
    roi = bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return "unknown"
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, (0, 70, 60), (10, 255, 255))
    red2 = cv2.inRange(hsv, (160, 70, 60), (179, 255, 255))
    red = cv2.bitwise_or(red1, red2)
    green = cv2.inRange(hsv, (35, 70, 60), (90, 255, 255))
    red_score = float(cv2.countNonZero(red))
    green_score = float(cv2.countNonZero(green))
    total = float(roi.shape[0] * roi.shape[1]) or 1.0
    if red_score / total > 0.03 and red_score > green_score * 1.2:
        return "red"
    if green_score / total > 0.03 and green_score > red_score * 1.2:
        return "green"
    return "unknown"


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
        self.fps = float(fps)
        frames: list[np.ndarray] = []
        with Image.open(self.gif_path) as im:
            for f in ImageSequence.Iterator(im):
                rgba = np.array(f.convert("RGBA"))
                frames.append(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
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


def _draw_jaywalk_card(
    bgr: np.ndarray,
    *,
    jaywalkers_count: int,
    light_color: str,
    status_txt: str,
) -> np.ndarray:
    """
    Top-left card panel:
    - Jaywalkers (count)
    - Traffic light (RED/GREEN/NONE)
    - Status (SAFE/WARNING)
    """
    status_u = str(status_txt).strip().upper()
    is_warning = status_u == "WARNING"
    accent_rgba = (255, 90, 90, 255) if is_warning else (160, 220, 160, 255)
    accent_bgr = (0, 0, 255) if is_warning else (0, 255, 0)

    tl_u = str(light_color).strip().lower()
    if tl_u == "red":
        tl_rgba = (255, 90, 90, 255)
        tl_bgr = (0, 0, 255)
        tl_txt = "RED"
    elif tl_u == "green":
        tl_rgba = (160, 220, 160, 255)
        tl_bgr = (0, 255, 0)
        tl_txt = "GREEN"
    else:
        tl_rgba = (220, 220, 220, 255)
        tl_bgr = (200, 200, 200)
        tl_txt = "NONE"

    try:
        from PIL import Image, ImageDraw, ImageFont  # pillow required

        h, w = bgr.shape[:2]
        base = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        fp = _get_font_paths()
        try:
            # Larger UI (user request)
            font_title = ImageFont.truetype(fp["title"], 52)
            font_label = ImageFont.truetype(fp["label"], 42)
            font_value = ImageFont.truetype(fp["value"], 56)
        except Exception:
            font_title = ImageFont.load_default()
            font_label = ImageFont.load_default()
            font_value = ImageFont.load_default()

        card_w = 820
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

        title = "JAYWALK STATUS"
        _, title_h = _text_size(title, font_title)
        _, r1_h = _text_size("Jaywalkers:", font_label)
        v1_w, v1_h = _text_size(str(int(jaywalkers_count)), font_value)
        _, r2_h = _text_size("Traffic:", font_label)
        v2_w, v2_h = _text_size(tl_txt, font_value)
        _, r3_h = _text_size("Status:", font_label)
        v3_w, v3_h = _text_size(status_u, font_value)

        divider_gap_top = 14
        divider_gap_bottom = 18
        card_h = (
            pad_y
            + title_h
            + divider_gap_top
            + 2
            + divider_gap_bottom
            + max(r1_h, v1_h)
            + row_gap
            + max(r2_h, v2_h)
            + row_gap
            + max(r3_h, v3_h)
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

        r1_y0 = div_y + divider_gap_bottom
        draw.text((x0 + pad_x, r1_y0), "Jaywalkers:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v1_w, r1_y0 - 4), f"{int(jaywalkers_count)}", font=font_value, fill=(255, 255, 255, 255))

        r2_y0 = r1_y0 + max(r1_h, v1_h) + row_gap
        draw.text((x0 + pad_x, r2_y0), "Traffic:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v2_w, r2_y0 - 4), tl_txt, font=font_value, fill=tl_rgba)

        r3_y0 = r2_y0 + max(r2_h, v2_h) + row_gap
        draw.text((x0 + pad_x, r3_y0), "Status:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v3_w, r3_y0 - 4), status_u, font=font_value, fill=accent_rgba)

        out = Image.alpha_composite(base, overlay).convert("RGB")
        return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
    except Exception:
        out = bgr.copy()
        cv2.rectangle(out, (20, 20), (860, 260), (25, 35, 40), -1)
        cv2.putText(out, "JAYWALK STATUS", (40, 65), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (230, 230, 230), 3)
        cv2.putText(out, f"Jaywalkers: {int(jaywalkers_count)}", (40, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.15, (255, 255, 255), 3)
        cv2.putText(out, f"Traffic: {tl_txt}", (40, 185), cv2.FONT_HERSHEY_SIMPLEX, 1.15, tl_bgr, 3)
        cv2.putText(out, f"Status: {status_u}", (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.15, accent_bgr, 3)
        return out


@dataclass
class PersonCrossState:
    last_zone: str = ""
    path: list[str] = field(default_factory=list)
    crossing_active: bool = False
    crosswalk_frames: int = 0
    crossing_start_sec: float = 0.0
    last_seen_sec: float = 0.0
    # For "red light entry" rule: avoid spamming while the person remains on the road
    red_entry_latched: bool = False


def _update_zone_path(st: PersonCrossState, zone: str, t_sec: float) -> None:
    if zone != st.last_zone:
        st.last_zone = zone
        if zone:
            st.path.append(zone)
            if len(st.path) > 10:
                st.path = st.path[-10:]
    if not st.crossing_active and len(st.path) >= 2:
        a, b = st.path[-2], st.path[-1]
        if (a == "sidewalk_a" and b == "road_a") or (a == "sidewalk_b" and b == "road_b"):
            st.crossing_active = True
            st.crosswalk_frames = 0
            st.crossing_start_sec = t_sec


def _crossing_complete(st: PersonCrossState) -> Optional[str]:
    p = st.path[-4:] if len(st.path) >= 3 else st.path
    s = "->".join(p)
    if "sidewalk_a->road_a->road_b" in s:
        return "a_to_b"
    if "sidewalk_b->road_b->road_a" in s:
        return "b_to_a"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Jaywalk detector (zones + traffic light + crosswalk polygon)")
    ap.add_argument("--weights", type=str, default=DEFAULT_WEIGHTS)
    ap.add_argument("--video", type=str, default=DEFAULT_VIDEO)
    ap.add_argument("--output-dir", type=str, default="")

    # Logic crosswalk polygon (used_crosswalk 판단용) - 기존 로직 그대로 유지
    ap.add_argument("--crosswalk-json", type=str, default=DEFAULT_CROSSWALK_JSON)

    # Visualization crosswalk polygons (user request: replace drawn crosswalk with these)
    ap.add_argument("--crosswalk-a-json", type=str, default=DEFAULT_CROSSWALK_A_JSON)
    ap.add_argument("--crosswalk-b-json", type=str, default=DEFAULT_CROSSWALK_B_JSON)
    ap.add_argument("--sidewalk-a-json", type=str, default=DEFAULT_SIDEWALK_A_JSON)
    ap.add_argument("--road-a-json", type=str, default=DEFAULT_ROAD_A_JSON)
    ap.add_argument("--road-b-json", type=str, default=DEFAULT_ROAD_B_JSON)
    ap.add_argument("--sidewalk-b-json", type=str, default=DEFAULT_SIDEWALK_B_JSON)

    ap.add_argument("--alert-gif", type=str, default=DEFAULT_ALERT_GIF)
    ap.add_argument("--gif-size", type=int, default=480)
    ap.add_argument("--gif-margin", type=int, default=15)
    ap.add_argument("--gif-fps", type=float, default=25.0)

    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--person-conf", type=float, default=0.25)
    ap.add_argument("--light-conf", type=float, default=0.25)
    ap.add_argument("--roi-point", type=str, default="bottom_center", choices=["bottom_center", "center"])

    ap.add_argument("--polygon-alpha", type=float, default=0.20)
    ap.add_argument("--crosswalk-min-frames", type=int, default=3)
    ap.add_argument("--alarm-hold-seconds", type=float, default=5.0)
    ap.add_argument("--light-hold-seconds", type=float, default=2.0)
    ap.add_argument("--illegal-on-green", action="store_true")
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
        out_dir = Path("/workspace/output") / f"jaywalk_{video.stem}"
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

    # Crosswalk polygon for LOGIC (keep original behavior)
    crosswalk = _load_polygon_scaled(args.crosswalk_json, frame_w=W, frame_h=H)

    # Crosswalk polygons for VISUALIZATION only (user-specified)
    crosswalk_a = _load_polygon_scaled(args.crosswalk_a_json, frame_w=W, frame_h=H)
    crosswalk_b = _load_polygon_scaled(args.crosswalk_b_json, frame_w=W, frame_h=H)
    sidewalk_a = _load_polygon_scaled(args.sidewalk_a_json, frame_w=W, frame_h=H)
    road_a = _load_polygon_scaled(args.road_a_json, frame_w=W, frame_h=H)
    road_b = _load_polygon_scaled(args.road_b_json, frame_w=W, frame_h=H)
    sidewalk_b = _load_polygon_scaled(args.sidewalk_b_json, frame_w=W, frame_h=H)

    gif = GifIndicator(args.alert_gif, fps=float(args.gif_fps))

    # Sticky light state (no unknown display)
    last_light_color = "none"  # red | green | none
    last_light_detected_sec = -1e9

    states: Dict[int, PersonCrossState] = {}
    last_alarm_sec = -1e9

    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            t_sec = float(frame_idx) / float(fps if fps > 1e-6 else 30.0)

            results = model.predict(
                source=frame,
                imgsz=int(args.imgsz),
                conf=float(args.conf),
                iou=float(args.iou),
                classes=[COCO_PERSON, COCO_TRAFFIC_LIGHT],
                verbose=False,
            )

            det_person: list[list[float]] = []
            light_bbox: Optional[tuple[int, int, int, int]] = None
            light_conf_best = -1.0
            light_color_now = "unknown"

            if results:
                r0 = results[0]
                boxes = getattr(r0, "boxes", None)
                if boxes is not None and getattr(boxes, "xyxy", None) is not None:
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy() if getattr(boxes, "conf", None) is not None else None
                    clses = boxes.cls.cpu().numpy() if getattr(boxes, "cls", None) is not None else None
                    for i, (x1, y1, x2, y2) in enumerate(xyxy):
                        c = int(clses[i]) if clses is not None and i < len(clses) else -1
                        s = float(confs[i]) if confs is not None and i < len(confs) else 0.0
                        if c == COCO_PERSON and s >= float(args.person_conf):
                            det_person.append([float(x1), float(y1), float(x2), float(y2), float(s), 0.0])
                        elif c == COCO_TRAFFIC_LIGHT and s >= float(args.light_conf):
                            if s > light_conf_best:
                                light_conf_best = s
                                light_bbox = (int(x1), int(y1), int(x2), int(y2))

            if light_bbox is not None:
                light_color_now = _classify_traffic_light_color(frame, light_bbox)
                if light_color_now in {"red", "green"}:
                    last_light_color = light_color_now
                last_light_detected_sec = t_sec

            light_available = (t_sec - last_light_detected_sec) <= float(args.light_hold_seconds) and last_light_detected_sec > -1e8
            light_color_effective = last_light_color if last_light_color in {"red", "green"} else "none"

            det_arr = np.asarray(det_person, dtype=np.float32) if det_person else np.empty((0, 6), dtype=np.float32)
            trk_out = tracker.update(det_arr)
            trk_arr = trk_out[0] if isinstance(trk_out, tuple) else trk_out
            trk_arr_np = np.asarray(trk_arr, dtype=np.float32) if trk_arr is not None else np.empty((0, 7), dtype=np.float32)

            viz = frame.copy()

            # Crosswalk polygons (2) VISUALIZATION in the same color/style as previous crosswalk
            overlay = viz.copy()
            cv2.fillPoly(overlay, [crosswalk_a, crosswalk_b], (255, 0, 0))
            cv2.polylines(overlay, [crosswalk_a, crosswalk_b], True, (255, 255, 255), 4, cv2.LINE_AA)
            cv2.addWeighted(overlay, float(np.clip(args.polygon_alpha, 0.0, 1.0)), viz, 1.0 - float(np.clip(args.polygon_alpha, 0.0, 1.0)), 0.0, dst=viz)

            # Light bbox colored by sticky state
            if light_bbox is not None:
                x1, y1, x2, y2 = light_bbox
                if light_color_effective == "red":
                    col = (0, 0, 255)
                    tl_txt = "TL:red"
                elif light_color_effective == "green":
                    col = (0, 255, 0)
                    tl_txt = "TL:green"
                else:
                    col = (0, 255, 255)
                    tl_txt = "TL"
                cv2.rectangle(viz, (x1, y1), (x2, y2), col, 3)
                cv2.putText(viz, tl_txt, (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2, cv2.LINE_AA)

            jaywalk_now = False
            jaywalkers_now: set[int] = set()  # trigger-only (kept for debug/legacy)
            jaywalkers_red_in_crosswalk: set[int] = set()  # for card count (user request)
            active_ids: set[int] = set()

            for row in trk_arr_np.reshape((-1, trk_arr_np.shape[-1])) if trk_arr_np.size else []:
                if row.shape[0] < 7:
                    continue
                x1, y1, x2, y2, _conf, _cls, tid = row[:7]
                tid_i = int(tid)
                active_ids.add(tid_i)
                st = states.get(tid_i)
                if st is None:
                    st = PersonCrossState()
                    states[tid_i] = st
                st.last_seen_sec = t_sec

                if str(args.roi_point) == "center":
                    px, py = _center_xyxy(float(x1), float(y1), float(x2), float(y2))
                else:
                    px, py = _bottom_center_xyxy(float(x1), float(y1), float(x2), float(y2))

                # Card count rule (user request):
                # When traffic light is RED, count persons inside DEFAULT_CROSSWALK_JSON (logic crosswalk polygon),
                # regardless of the visualized crosswalk A/B.
                if light_available and light_color_effective == "red":
                    if _point_in_poly(crosswalk, px, py) or _point_in_poly(crosswalk_a, px, py) or _point_in_poly(crosswalk_b, px, py):
                        jaywalkers_red_in_crosswalk.add(tid_i)

                zone = ""
                if _point_in_poly(sidewalk_a, px, py):
                    zone = "sidewalk_a"
                elif _point_in_poly(road_a, px, py):
                    zone = "road_a"
                elif _point_in_poly(road_b, px, py):
                    zone = "road_b"
                elif _point_in_poly(sidewalk_b, px, py):
                    zone = "sidewalk_b"

                _update_zone_path(st, zone, t_sec)
                # Crosswalk usage for LOGIC: keep original crosswalk polygon behavior
                if st.crossing_active and _point_in_poly(crosswalk, px, py):
                    st.crosswalk_frames += 1

                # NEW RULE (user request):
                # If traffic light is RED, entering the road from sidewalk is immediately jaywalking,
                # even if the person doesn't complete the full crossing.
                if light_available and light_color_effective == "red":
                    if len(st.path) >= 2:
                        a, b = st.path[-2], st.path[-1]
                        red_entry = (a == "sidewalk_a" and b == "road_a") or (a == "sidewalk_b" and b == "road_b")
                        if red_entry and (not st.red_entry_latched):
                            jaywalk_now = True
                            jaywalkers_now.add(tid_i)
                            last_alarm_sec = t_sec
                            st.red_entry_latched = True
                            if args.debug:
                                print(
                                    f"[JAYWALK-RED-ENTRY] t={t_sec:.2f} id={tid_i} {a}->{b} "
                                    f"light_avail={light_available} light={light_color_effective}",
                                    flush=True,
                                )

                # Reset latch when back on sidewalk
                if zone in {"sidewalk_a", "sidewalk_b"}:
                    st.red_entry_latched = False

                direction = _crossing_complete(st)
                if direction is not None:
                    used_crosswalk = st.crosswalk_frames >= int(args.crosswalk_min_frames)
                    illegal = False
                    if light_available and light_color_effective in {"red", "green"}:
                        if light_color_effective == "red":
                            illegal = True
                        if light_color_effective == "green" and bool(args.illegal_on_green):
                            illegal = True
                    else:
                        illegal = not used_crosswalk

                    if illegal:
                        jaywalk_now = True
                        jaywalkers_now.add(tid_i)
                        last_alarm_sec = t_sec
                        if args.debug:
                            print(f"[JAYWALK] t={t_sec:.2f} id={tid_i} dir={direction} light_avail={light_available} light={light_color_effective} used_xwalk={used_crosswalk}")

                    st.crossing_active = False
                    st.crosswalk_frames = 0
                    st.path = st.path[-2:]

                cv2.rectangle(viz, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                # Do not draw tracking info text; bbox only (user request)

            for tid_i in list(states.keys()):
                if (t_sec - float(states[tid_i].last_seen_sec)) > 3.0:
                    del states[tid_i]

            alarm_on = jaywalk_now or ((t_sec - last_alarm_sec) <= float(args.alarm_hold_seconds) and last_alarm_sec > -1e8)

            # Card panel (top-left): jaywalkers count + traffic light + status
            # Jaywalkers count (user request): when RED, count persons in DEFAULT_CROSSWALK_JSON; otherwise show 0.
            card_status = "WARNING" if alarm_on else "SAFE"
            tl_card = light_color_effective if light_available else "none"
            jaywalkers_count_card = int(len(jaywalkers_red_in_crosswalk)) if (light_available and light_color_effective == "red") else 0
            viz = _draw_jaywalk_card(viz, jaywalkers_count=jaywalkers_count_card, light_color=tl_card, status_txt=card_status)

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


