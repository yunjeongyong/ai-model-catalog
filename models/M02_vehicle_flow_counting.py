"""
Dual-lane traffic flow counter (Downbound + Upbound) using YOLO + ByteTracker + polygon ROI.

Requirements (user):
- Video: /root/xaiva/video/13763890_3840_2160_25fps.mp4  (docker: /root/xaiva -> /workspace)
- Downbound polygon: /root/xaiva/output_seg/points_20260121_140656.json
- Upbound polygon  : /root/xaiva/output_seg/points_20260121_140734.json
- Vehicle detection: YOLO model /workspace/models/yolov12l.pt (Ultralytics)
- Count vehicles entering each polygon (outside -> inside) with tracking IDs
- Overlay UI (PIL cards):
  - Downbound card at top-left
  - Upbound card at top-right
  - Arrow moved next to "FLOW" on the title line, 2x bigger
  - Display title + Vehicle Counting + Δ(5s)

Output:
- /workspace/output/dual_lane_<video_stem>/output_video.mp4
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np


DEFAULT_WEIGHTS = "/workspace/models/yolov12l.pt"
DEFAULT_VIDEO = "/workspace/video/13763890_3840_2160_25fps.mp4"
DEFAULT_DOWN_POLYGON_JSON = "/workspace/output_seg/points_20260121_140656.json"
DEFAULT_UP_POLYGON_JSON = "/workspace/output_seg/points_20260121_140734.json"

# COCO vehicle classes (Ultralytics): car=2, motorcycle=3, bus=5, truck=7
DEFAULT_VEHICLE_CLASSES = "2,3,5,7"


def _maybe_remap_root_xaiva_to_workspace(p: str) -> str:
    if p.startswith("/root/xaiva/"):
        return "/workspace/" + p[len("/root/xaiva/") :]
    if p.startswith("/xaiva/"):
        return "/workspace/" + p[len("/xaiva/") :]
    return p


def _import_ultralytics_yolo():
    """Import ultralytics YOLO. Fallback to XIITotalEngine vendored ultralytics."""
    try:
        from ultralytics import YOLO  # type: ignore

        return YOLO
    except Exception:
        vendored = Path("/workspace/XIITotalEngine/model_manager/3rdparty/ultralytics")
        sys.path.insert(0, str(vendored))
        from ultralytics import YOLO  # type: ignore

        return YOLO


def _load_polygon_scaled(json_path: str, *, frame_w: int, frame_h: int) -> np.ndarray:
    p = Path(_maybe_remap_root_xaiva_to_workspace(json_path))
    if not p.exists():
        raise FileNotFoundError(f"Polygon JSON not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))

    points = None
    polys = data.get("polygons")
    if isinstance(polys, list) and polys and isinstance(polys[0], dict):
        points = polys[0].get("points")
    if points is None:
        points = data.get("points_used")
    if not isinstance(points, list) or len(points) < 3:
        raise ValueError(f"Polygon needs >=3 points: {p}")

    img_size = data.get("image_size")
    if isinstance(img_size, list) and len(img_size) == 2:
        src_w, src_h = int(img_size[0]), int(img_size[1])
    else:
        src_w, src_h = frame_w, frame_h

    sx = float(frame_w) / float(src_w) if src_w > 0 else 1.0
    sy = float(frame_h) / float(src_h) if src_h > 0 else 1.0

    pts = np.array(points, dtype=np.float32).reshape((-1, 2))
    pts[:, 0] *= sx
    pts[:, 1] *= sy
    return pts.astype(np.int32).reshape((-1, 1, 2))


def _bottom_center_xyxy(x1: float, y1: float, x2: float, y2: float) -> tuple[float, float]:
    return (0.5 * (x1 + x2), float(y2))


def _point_in_poly(contour: np.ndarray, x: float, y: float) -> bool:
    return cv2.pointPolygonTest(contour, (float(x), float(y)), False) >= 0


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


def _draw_cards_pil(
    bgr: np.ndarray,
    *,
    down_count: int,
    down_delta: int,
    up_count: int,
    up_delta: int,
) -> np.ndarray:
    """Render two cards using PIL (RGBA overlay) and composite back to BGR."""
    from PIL import Image, ImageDraw, ImageFont  # pillow required

    h, w = bgr.shape[:2]
    base = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    fp = _get_font_paths()
    try:
        font_title = ImageFont.truetype(fp["title"], 26)
        font_label = ImageFont.truetype(fp["label"], 22)
        font_value = ImageFont.truetype(fp["value"], 32)
        font_arrow = ImageFont.truetype(fp["value"], 64)  # 2x of 32
    except Exception:
        font_title = ImageFont.load_default()
        font_label = ImageFont.load_default()
        font_value = ImageFont.load_default()
        font_arrow = ImageFont.load_default()

    card_w = 420
    card_h = 240
    card_y = 60
    margin = 30
    left_x = margin
    right_x = max(margin, w - card_w - margin)

    bg_color = (25, 35, 40, 170)
    radius = 20

    def draw_card(x: int, title: str, count: int, delta: int, arrow: str, accent_color: tuple[int, int, int, int]):
        try:
            draw.rounded_rectangle((x, card_y, x + card_w, card_y + card_h), radius=radius, fill=bg_color)
        except Exception:
            draw.rectangle((x, card_y, x + card_w, card_y + card_h), fill=bg_color)

        draw.text((x + 24, card_y + 20), title, font=font_title, fill=(230, 230, 230, 255))

        # Arrow next to FLOW, aligned to right of title line
        try:
            bbox = draw.textbbox((0, 0), arrow, font=font_arrow)
            aw = bbox[2] - bbox[0]
        except Exception:
            aw = 60
        arrow_x = x + card_w - 24 - aw
        arrow_y = card_y + 8
        draw.text((arrow_x, arrow_y), arrow, font=font_arrow, fill=accent_color)

        # Divider
        draw.line((x + 24, card_y + 60, x + card_w - 24, card_y + 60), fill=(255, 255, 255, 60), width=1)

        # Vehicle Counting
        draw.text((x + 24, card_y + 85), "Vehicle Counting:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x + card_w - 80, card_y + 80), f"{count}", font=font_value, fill=(255, 255, 255, 255))

        # Delta
        draw.text((x + 24, card_y + 140), "Δ (5s):", font=font_label, fill=(200, 200, 200, 255))
        dtxt = f"+{delta}" if delta >= 0 else f"{delta}"
        draw.text((x + card_w - 80, card_y + 135), dtxt, font=font_value, fill=accent_color)

    draw_card(
        left_x,
        "DOWNBOUND TRAFFIC FLOW",
        count=int(down_count),
        delta=int(down_delta),
        arrow="↓",
        accent_color=(120, 180, 255, 255),
    )
    draw_card(
        right_x,
        "UPBOUND TRAFFIC FLOW",
        count=int(up_count),
        delta=int(up_delta),
        arrow="↑",
        accent_color=(160, 220, 160, 255),
    )

    out = Image.alpha_composite(base, overlay).convert("RGB")
    return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)


def main() -> int:
    ap = argparse.ArgumentParser(description="Dual-lane vehicle counting with PIL card overlay")
    ap.add_argument("--weights", type=str, default=DEFAULT_WEIGHTS)
    ap.add_argument("--video", type=str, default=DEFAULT_VIDEO)
    ap.add_argument("--down-polygon-json", type=str, default=DEFAULT_DOWN_POLYGON_JSON)
    ap.add_argument("--up-polygon-json", type=str, default=DEFAULT_UP_POLYGON_JSON)
    ap.add_argument("--output-dir", type=str, default="")

    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--classes", type=str, default=DEFAULT_VEHICLE_CLASSES)

    ap.add_argument("--polygon-alpha", type=float, default=0.18)
    ap.add_argument("--draw-polygons", action="store_true", help="Draw down/up polygon overlay (default: on)")
    ap.add_argument("--no-polygons", action="store_true")
    ap.add_argument("--delta-window-seconds", type=float, default=5.0)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    weights = Path(_maybe_remap_root_xaiva_to_workspace(args.weights))
    video = Path(_maybe_remap_root_xaiva_to_workspace(args.video))
    if not weights.exists():
        raise FileNotFoundError(f"weights not found: {weights}")
    if not video.exists():
        raise FileNotFoundError(f"video not found: {video}")

    out_dir = Path(_maybe_remap_root_xaiva_to_workspace(args.output_dir)) if str(args.output_dir).strip() else None
    if out_dir is None:
        out_dir = Path("/workspace/output") / f"dual_lane_{video.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "output_video.mp4"

    YOLO = _import_ultralytics_yolo()
    model = YOLO(str(weights))

    # ByteTracker from XIITotalEngine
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

    cls = [int(x.strip()) for x in str(args.classes).split(",") if x.strip() != ""]

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    down_poly = _load_polygon_scaled(args.down_polygon_json, frame_w=W, frame_h=H)
    up_poly = _load_polygon_scaled(args.up_polygon_json, frame_w=W, frame_h=H)

    draw_polys = (not args.no_polygons) and (args.draw_polygons or True)
    poly_alpha = float(np.clip(float(args.polygon_alpha), 0.0, 1.0))

    counted_down: set[int] = set()
    counted_up: set[int] = set()
    track_direction: dict[int, str] = {}  # tid -> "down" | "up"
    prev_inside_down: dict[int, bool] = {}
    prev_inside_up: dict[int, bool] = {}

    win_s = float(args.delta_window_seconds)
    hist_down: deque[tuple[float, int]] = deque()
    hist_up: deque[tuple[float, int]] = deque()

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
                classes=cls if cls else None,
                verbose=False,
            )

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
            trk_arr = trk_out[0] if isinstance(trk_out, tuple) and len(trk_out) >= 1 else trk_out
            trk_arr_np = np.asarray(trk_arr, dtype=np.float32) if trk_arr is not None else np.empty((0, 7), dtype=np.float32)

            viz = frame.copy()

            if draw_polys:
                overlay = viz.copy()
                cv2.fillPoly(overlay, [down_poly], (255, 200, 120))
                cv2.polylines(overlay, [down_poly], True, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.fillPoly(overlay, [up_poly], (160, 220, 160))
                cv2.polylines(overlay, [up_poly], True, (255, 255, 255), 3, cv2.LINE_AA)
                cv2.addWeighted(overlay, poly_alpha, viz, 1.0 - poly_alpha, 0.0, dst=viz)

            for row in trk_arr_np.reshape((-1, trk_arr_np.shape[-1])) if trk_arr_np.size else []:
                if row.shape[0] < 7:
                    continue
                x1, y1, x2, y2, _conf, _cls, tid = row[:7]
                tid_i = int(tid)
                dirn = track_direction.get(tid_i, "")

                px, py = _bottom_center_xyxy(float(x1), float(y1), float(x2), float(y2))
                inside_down = _point_in_poly(down_poly, px, py) if dirn in {"", "down"} else False
                inside_up = _point_in_poly(up_poly, px, py) if dirn in {"", "up"} else False

                was_down = bool(prev_inside_down.get(tid_i, False))
                was_up = bool(prev_inside_up.get(tid_i, False))

                if inside_down and (not was_down) and tid_i not in counted_down and tid_i not in counted_up:
                    counted_down.add(tid_i)
                    track_direction[tid_i] = "down"
                if inside_up and (not was_up) and tid_i not in counted_up and tid_i not in counted_down:
                    counted_up.add(tid_i)
                    track_direction[tid_i] = "up"

                prev_inside_down[tid_i] = inside_down
                prev_inside_up[tid_i] = inside_up

            hist_down.append((t_sec, len(counted_down)))
            hist_up.append((t_sec, len(counted_up)))
            while hist_down and (t_sec - hist_down[0][0]) > win_s:
                hist_down.popleft()
            while hist_up and (t_sec - hist_up[0][0]) > win_s:
                hist_up.popleft()
            base_down = hist_down[0][1] if hist_down else len(counted_down)
            base_up = hist_up[0][1] if hist_up else len(counted_up)
            delta_down = int(len(counted_down) - int(base_down))
            delta_up = int(len(counted_up) - int(base_up))

            viz = _draw_cards_pil(viz, down_count=len(counted_down), down_delta=delta_down, up_count=len(counted_up), up_delta=delta_up)
            writer.write(viz)

            frame_idx += 1
            if bool(args.debug) and frame_idx % 300 == 0:
                print(f"[INFO] frame={frame_idx} down={len(counted_down)} up={len(counted_up)}", flush=True)

    finally:
        cap.release()
        writer.release()

    print(f"[OK] Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


