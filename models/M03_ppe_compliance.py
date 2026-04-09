#!/usr/bin/env python3
"""
Helmet wearing check on video (YOLO + ByteTracker).

User request:
- Use a helmet-trained YOLO model (e.g. /root/xaiva/test_files/crop_helmet_yolo12l.pt) (may be helmet-only)
- Detect people in /root/xaiva/video/fac_video2.mp4 using a general YOLO model
- Determine whether each person is wearing a helmet properly
- Apply tracking after helmet detection

Implementation notes:
- We run TWO YOLO models:
  - Person detector model (e.g. yolov12l.pt) for person bboxes
  - Helmet detector model (crop_helmet_yolo12l.pt) for helmet bboxes
- We track PERSON boxes and HELMET boxes using ByteTracker (track_id stability).
- Helmet wearing is evaluated per tracked person by checking if any HELMET box overlaps
  the person's "head region" (top fraction of the person bbox).
- Paths are remapped from /root/xaiva -> /workspace for Docker-mounted environment.
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


DEFAULT_WEIGHTS = "/workspace/test_files/crop_helmet_yolo12l.pt"
DEFAULT_PERSON_WEIGHTS = "/workspace/models/yolov12l.pt"
DEFAULT_VIDEO = "/workspace/video/fac_video2.mp4"


def _maybe_remap_root_xaiva_to_workspace(p: str) -> str:
    if p.startswith("/root/xaiva/"):
        return "/workspace/" + p[len("/root/xaiva/") :]
    if p.startswith("/xaiva/"):
        return "/workspace/" + p[len("/xaiva/") :]
    return p


def _resolve_existing_path(p: str) -> Path:
    """
    Accept both /root/xaiva/... and /workspace/... paths robustly.
    Prefer the original path if it exists; otherwise try remapped.
    """
    p0 = Path(p)
    if p0.exists():
        return p0
    return Path(_maybe_remap_root_xaiva_to_workspace(p))


def _maybe_add_yolov13_to_syspath(*, enable: bool) -> None:
    """
    If the repo contains a local YOLOv13/Ultralytics tree, prefer it so we can load .engine/.pt produced by it.
    """
    if not bool(enable):
        return
    candidates = [
        Path("/workspace/test_files/yolov13"),
        Path("/root/xaiva/test_files/yolov13"),
    ]
    for p in candidates:
        if p.exists():
            sys.path.insert(0, str(p))
            return


def _import_ultralytics_yolo(*, prefer_yolov13: bool):
    # IMPORTANT:
    # - yolov12 weights are NOT compatible with yolov13 codebase.
    # - Only prefer yolov13 ultralytics when explicitly using a yolov13-produced weight (e.g. best.pt/best.engine).
    _maybe_add_yolov13_to_syspath(enable=bool(prefer_yolov13))
    try:
        from ultralytics import YOLO  # type: ignore

        return YOLO
    except Exception:
        # Fallback to repo vendored ultralytics
        sys.path.insert(0, "/workspace/XIITotalEngine/model_manager/3rdparty/ultralytics")
        from ultralytics import YOLO  # type: ignore

        return YOLO


def _import_bytetracker_create():
    sys.path.insert(0, "/workspace/XIITotalEngine/model_manager/interfaces")
    from CLOUD.A_ByteTracker.tracker_module import create_tracker  # type: ignore

    return create_tracker


def _get_font_paths() -> dict[str, str]:
    # Match the "card" UI style used in run_yolo_vehicle_dual_lane_counter.py
    candidates = [Path.cwd(), Path("/workspace"), Path("/workspace/XIITotalEngine")]
    for d in candidates:
        a = d / "Inter-SemiBold.ttf"
        b = d / "Inter-Regular.ttf"
        c = d / "Inter-Medium.ttf"
        if a.exists() and b.exists() and c.exists():
            return {"title": str(a), "label": str(b), "value": str(c)}
    dejavu = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return {"title": dejavu, "label": dejavu, "value": dejavu}


def _draw_helmet_card(
    bgr: np.ndarray,
    *,
    total_persons: int,
    helmet_count: int,
) -> np.ndarray:
    """
    Draw a top-left status card (similar style to run_yolo_vehicle_dual_lane_counter.py).
    Uses PIL if available; falls back to OpenCV if PIL is not available.
    """
    # NOTE (user request):
    # - Do NOT display "NO PERSON" / "NO HELMET" type messages.
    # - Avoid red warning text that flickers; prefer stable display.
    # We therefore only show a neutral status line.
    if int(helmet_count) > 0:
        status_txt = "HELMET OK"
    else:
        status_txt = "HELMET CHECK"
    # Sky-blue accent (BGR=255,200,0) -> RGB=(0,200,255)
    accent_bgr = (255, 200, 0)
    accent_rgba = (0, 200, 255, 255)

    # Try PIL card rendering
    try:
        from PIL import Image, ImageDraw, ImageFont  # pillow required

        h, w = bgr.shape[:2]
        base = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        fp = _get_font_paths()
        try:
            font_title = ImageFont.truetype(fp["title"], 40)
            font_label = ImageFont.truetype(fp["label"], 34)
            font_value = ImageFont.truetype(fp["value"], 44)
        except Exception:
            font_title = ImageFont.load_default()
            font_label = ImageFont.load_default()
            font_value = ImageFont.load_default()

        card_w = 640
        card_x = 30
        card_y = 30
        pad_x = 28
        pad_y = 22
        row_gap = 16
        bg_color = (25, 35, 40, 170)
        radius = 18

        def _text_size(txt: str, fnt) -> tuple[int, int]:
            try:
                b = draw.textbbox((0, 0), txt, font=fnt)
                return int(b[2] - b[0]), int(b[3] - b[1])
            except Exception:
                return (len(txt) * 10, 20)

        title = "HELMET WEARING STATUS"
        title_w, title_h = _text_size(title, font_title)
        s_w, s_h = _text_size(status_txt, font_value)
        r1_w, r1_h = _text_size("Persons:", font_label)
        r2_w, r2_h = _text_size("Helmets:", font_label)
        v1_w, v1_h = _text_size(str(total_persons), font_value)
        v2_txt = f"{int(helmet_count)}"
        v2_w, v2_h = _text_size(v2_txt, font_value)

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
            + max(s_h, 10)
            + pad_y
        )

        x0, y0 = card_x, card_y
        x1, y1 = card_x + card_w, card_y + card_h
        try:
            draw.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=bg_color)
        except Exception:
            draw.rectangle((x0, y0, x1, y1), fill=bg_color)

        # Title
        draw.text((x0 + pad_x, y0 + pad_y), title, font=font_title, fill=(230, 230, 230, 255))

        # Divider
        div_y = y0 + pad_y + title_h + divider_gap_top
        draw.line((x0 + 20, div_y, x1 - 20, div_y), fill=(255, 255, 255, 180), width=2)

        # Row 1
        r1_y0 = div_y + divider_gap_bottom
        draw.text((x0 + pad_x, r1_y0), "Persons:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v1_w, r1_y0 - 4), f"{total_persons}", font=font_value, fill=(255, 255, 255, 255))

        # Row 2
        r2_y0 = r1_y0 + max(r1_h, v1_h) + row_gap
        draw.text((x0 + pad_x, r2_y0), "Helmets:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v2_w, r2_y0 - 4), v2_txt, font=font_value, fill=accent_rgba)

        # Status line (bigger, centered-ish)
        r3_y0 = r2_y0 + max(r2_h, v2_h) + row_gap
        sx = x0 + pad_x
        draw.text((sx, r3_y0 - 2), status_txt, font=font_value, fill=accent_rgba)

        out = Image.alpha_composite(base, overlay).convert("RGB")
        return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
    except Exception:
        # Fallback to OpenCV
        viz = bgr
        cv2.rectangle(viz, (20, 20), (520, 150), (25, 35, 40), -1)
        cv2.putText(viz, "HELMET WEARING STATUS", (35, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 230, 230), 2, cv2.LINE_AA)
        cv2.putText(viz, f"Persons: {total_persons}", (35, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(viz, f"Helmets: {int(helmet_count)}", (35, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, accent_bgr, 2, cv2.LINE_AA)
        cv2.putText(viz, status_txt, (35, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.9, accent_bgr, 3, cv2.LINE_AA)
        return viz


def _names_to_id_map(names_obj) -> Dict[str, int]:
    out: Dict[str, int] = {}
    if isinstance(names_obj, dict):
        for k, v in names_obj.items():
            try:
                out[str(v).strip().lower()] = int(k)
            except Exception:
                continue
    elif isinstance(names_obj, list):
        for i, v in enumerate(names_obj):
            out[str(v).strip().lower()] = int(i)
    return out


def _bbox_xyxy_to_int(xyxy: np.ndarray) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = [int(v) for v in xyxy.tolist()]
    return x1, y1, x2, y2


def _iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = area_a + area_b - inter
    return float(inter / denom) if denom > 1e-6 else 0.0


def _helmet_is_white_hsv(
    frame_bgr: np.ndarray,
    bb: Tuple[float, float, float, float],
    *,
    s_max: float,
    v_min: float,
    white_frac_min: float,
    inner_crop_frac: float = 0.15,
) -> bool:
    """
    Heuristic: "white" helmet area tends to have low saturation and high value in HSV.
    We sample an inner crop to reduce background influence.
    """
    H, W = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bb]
    x1 = max(0.0, min(float(W - 1), x1))
    y1 = max(0.0, min(float(H - 1), y1))
    x2 = max(0.0, min(float(W), x2))
    y2 = max(0.0, min(float(H), y2))
    if x2 <= x1 + 2 or y2 <= y1 + 2:
        return False

    w = x2 - x1
    h = y2 - y1
    pad_x = float(inner_crop_frac) * w
    pad_y = float(inner_crop_frac) * h
    ix1 = int(max(0.0, x1 + pad_x))
    iy1 = int(max(0.0, y1 + pad_y))
    ix2 = int(min(float(W), x2 - pad_x))
    iy2 = int(min(float(H), y2 - pad_y))
    if ix2 <= ix1 + 2 or iy2 <= iy1 + 2:
        ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)

    crop = frame_bgr[iy1:iy2, ix1:ix2]
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Use pixel ratio instead of mean to avoid background mixing making colored objects look "white" on average.
    s = hsv[:, :, 1].astype(np.float32)
    v = hsv[:, :, 2].astype(np.float32)
    white_mask = (s <= float(s_max)) & (v >= float(v_min))
    white_frac = float(np.mean(white_mask.astype(np.float32))) if white_mask.size else 0.0
    return white_frac >= float(white_frac_min)


def _temporal_filter_helmets(
    current: List[Tuple[Tuple[float, float, float, float], float]],
    history: List[List[Tuple[Tuple[float, float, float, float], float]]],
    *,
    iou_thr: float,
    min_support: int,
    max_per_frame: int,
) -> List[Tuple[Tuple[float, float, float, float], float]]:
    """
    Temporal IoU filter for helmet detections (person-agnostic).
    Keeps the most consistent helmet across the last few frames and suppresses sporadic extras.
    """
    if not current:
        return []

    scored: List[Tuple[int, float, Tuple[float, float, float, float]]] = []
    for bb, conf in current:
        support = 0
        for prev in history:
            if any(_iou_xyxy(bb, bb2) >= float(iou_thr) for (bb2, _c2) in prev):
                support += 1
        scored.append((int(support), float(conf), bb))

    stable = [(sup, conf, bb) for (sup, conf, bb) in scored if sup >= int(min_support)]
    pool = stable if stable else scored
    pool.sort(key=lambda t: (t[0], t[1]), reverse=True)  # (support, conf)
    kept = pool[: max(1, int(max_per_frame))]
    return [(bb, float(conf)) for (_sup, conf, bb) in kept]


def _head_region_xyxy(person_xyxy: Tuple[float, float, float, float], head_frac: float) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = person_xyxy
    h = max(1.0, y2 - y1)
    hh = float(h * float(head_frac))
    return (x1, y1, x2, y1 + hh)


def _helmet_on_person(
    person_xyxy: Tuple[float, float, float, float],
    helmet_boxes_xyxy: List[Tuple[float, float, float, float]],
    *,
    head_frac: float,
    iou_thresh: float,
) -> bool:
    head = _head_region_xyxy(person_xyxy, head_frac=head_frac)
    for hb in helmet_boxes_xyxy:
        if _iou_xyxy(head, hb) >= float(iou_thresh):
            return True
        # fallback: helmet center inside head region
        cx = 0.5 * (hb[0] + hb[2])
        cy = 0.5 * (hb[1] + hb[3])
        if (head[0] <= cx <= head[2]) and (head[1] <= cy <= head[3]):
            return True
    return False


def _point_in_xyxy(x: float, y: float, box: Tuple[float, float, float, float]) -> bool:
    x1, y1, x2, y2 = box
    return (x1 <= x <= x2) and (y1 <= y <= y2)


def _filter_helmets_attached_to_persons(
    helmet_boxes_xyxy: List[Tuple[float, float, float, float]],
    person_boxes_xyxy: List[Tuple[float, float, float, float]],
    *,
    head_frac: float,
    min_head_iou: float,
    min_person_iou: float,
    require_center_in_person: bool,
) -> List[Tuple[float, float, float, float]]:
    """
    Reduce helmet false positives by keeping only helmets that are plausibly "attached" to a person:
    - Helmet must overlap the person's head region (IoU >= min_head_iou) OR have its center inside head region
    - And also overlap the person bbox a bit (IoU >= min_person_iou) (or center-in-person if enabled)
    """
    if not helmet_boxes_xyxy or not person_boxes_xyxy:
        return []

    kept: List[Tuple[float, float, float, float]] = []
    for hb in helmet_boxes_xyxy:
        hx1, hy1, hx2, hy2 = hb
        cx = 0.5 * (hx1 + hx2)
        cy = 0.5 * (hy1 + hy2)
        ok = False
        for pb in person_boxes_xyxy:
            head = _head_region_xyxy(pb, head_frac=head_frac)
            head_match = (_iou_xyxy(head, hb) >= float(min_head_iou)) or _point_in_xyxy(cx, cy, head)
            if not head_match:
                continue
            person_match = (_iou_xyxy(pb, hb) >= float(min_person_iou)) or (bool(require_center_in_person) and _point_in_xyxy(cx, cy, pb))
            if not person_match:
                continue
            ok = True
            break
        if ok:
            kept.append(hb)
    return kept


def main() -> int:
    ap = argparse.ArgumentParser(description="Helmet wearing check (YOLO + ByteTracker)")
    ap.add_argument(
        "--weights",
        type=str,
        default="",
        help="(Optional) Single-model mode: one YOLO weights file (.pt or .engine) that contains both 'person' and 'helmet' classes. "
        "If set, it overrides --person-weights and --helmet-weights.",
    )
    ap.add_argument("--person-weights", type=str, default=DEFAULT_PERSON_WEIGHTS, help="General detector weights (person)")
    ap.add_argument("--helmet-weights", type=str, default=DEFAULT_WEIGHTS, help="Helmet detector weights (helmet-only is OK)")
    ap.add_argument("--video", type=str, default=DEFAULT_VIDEO)
    ap.add_argument("--output-dir", type=str, default="")

    # YOLO
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--person-conf", type=float, default=0.10)
    ap.add_argument("--helmet-conf", type=float, default=0.50)
    ap.add_argument("--iou", type=float, default=0.45)

    # Classes (auto by name; override if needed)
    ap.add_argument("--person-class-id", type=int, default=-1, help="Override person class id (default: auto by name on person model)")
    ap.add_argument(
        "--helmet-class-id",
        type=int,
        default=-1,
        help="Override helmet class id (default: auto by name on helmet model; if single-class, uses 0)",
    )

    # Helmet temporal filtering (2~3 frame integration)
    ap.add_argument("--helmet-temporal-window-frames", type=int, default=3, help="Temporal window in frames (2~3 recommended)")
    ap.add_argument("--helmet-temporal-iou", type=float, default=0.50, help="IoU threshold for matching the same helmet across frames")
    ap.add_argument("--helmet-min-support", type=int, default=1, help="Require matches in at least N previous frames to keep a helmet")
    ap.add_argument("--helmet-max-per-frame", type=int, default=1, help="Keep at most this many helmets per frame after filtering")

    # Tracking
    ap.add_argument("--enable-tracking", action="store_true", help="Enable ByteTracker (default: on)")
    ap.add_argument("--no-tracking", action="store_true", help="Disable tracking")

    # Video slicing
    ap.add_argument("--start-seconds", type=float, default=0.0)
    ap.add_argument("--end-seconds", type=float, default=0.0)
    ap.add_argument("--skip-frames", type=int, default=1)

    # Visualization
    ap.add_argument("--draw-head-region", action="store_true", help="Draw head region (yellow)")
    ap.add_argument("--debug", action="store_true", help="Print debug info")
    ap.add_argument(
        "--display-hold-seconds",
        type=float,
        default=2.0,
        help="Hold the last displayed card values for N seconds to prevent flicker when detections drop briefly",
    )
    ap.add_argument(
        "--helmet-hold-seconds",
        type=float,
        default=2.0,
        help="Hold helmet presence for N seconds (card only) to prevent brief flicker",
    )
    ap.add_argument(
        "--helmet-color-filter",
        action="store_true",
        help="Enable color-consistency filter for the kept helmet bbox (useful when the true helmet is white and occasional colored FPs appear).",
    )
    ap.add_argument("--helmet-white-s-max", type=float, default=70.0, help="HSV saturation max for 'white' helmet")
    ap.add_argument("--helmet-white-v-min", type=float, default=160.0, help="HSV value min for 'white' helmet")
    ap.add_argument("--helmet-white-frac-min", type=float, default=0.55, help="Min fraction of pixels that must look white inside bbox")
    ap.add_argument("--helmet-color-ref-frames", type=int, default=20, help="Frames used to learn whether the stable helmet is white")
    ap.add_argument(
        "--helmet-color-ref-min-white-frac",
        type=float,
        default=0.70,
        help="If >= this fraction of reference samples are white, lock reference to WHITE and filter non-white helmets",
    )
    ap.add_argument(
        "--person-count-hold-seconds",
        type=float,
        default=3.0,
        help="For the top-left card count: keep a tracked person counted for N seconds after last seen (prevents count flicker)",
    )
    ap.add_argument(
        "--person-merge-iou",
        type=float,
        default=0.70,
        help="When tracking glitches create duplicate track_ids for the same person, merge them by bbox IoU >= this threshold (counting only)",
    )
    ap.add_argument(
        "--person-merge-center-dist-frac",
        type=float,
        default=0.60,
        help="Extra anti-spike merge: if IoU is low due to stutter but bbox centers are close, treat as same person. "
        "Threshold is (dist <= frac * max(bbox_w, bbox_h)).",
    )
    ap.add_argument(
        "--person-merge-min-height-ratio",
        type=float,
        default=0.50,
        help="Extra anti-spike merge: require min(height_ratio) between two bboxes to merge by center distance.",
    )
    ap.add_argument(
        "--person-confirm-frames",
        type=int,
        default=2,
        help="For the top-left card count: require a person instance to be observed for N frames before counting it (prevents spikes during video stutter)",
    )
    ap.add_argument(
        "--second-person-confirm-frames",
        type=int,
        default=6,
        help="If a second person appears, require it to persist for more frames before counting (reduces false 2-person spikes)",
    )
    ap.add_argument(
        "--second-person-min-center-dist-frac-frame",
        type=float,
        default=0.18,
        help="Only allow creating a 2nd person instance if its bbox center is at least this fraction of min(frame_w, frame_h) away "
        "from every already-confirmed person center.",
    )
    ap.add_argument(
        "--second-person-min-area-px2",
        type=float,
        default=8000.0,
        help="Only allow creating a 2nd person instance if its bbox area is at least this (filters small/ghost persons).",
    )

    args = ap.parse_args()

    if args.weights:
        args.person_weights = args.weights
        args.helmet_weights = args.weights

    person_weights = _resolve_existing_path(args.person_weights)
    helmet_weights = _resolve_existing_path(args.helmet_weights)
    video = _resolve_existing_path(args.video)
    if not person_weights.exists():
        raise FileNotFoundError(person_weights)
    if not helmet_weights.exists():
        raise FileNotFoundError(helmet_weights)
    if not video.exists():
        raise FileNotFoundError(video)

    out_dir = Path(_maybe_remap_root_xaiva_to_workspace(args.output_dir)) if args.output_dir else None
    if out_dir is None:
        out_dir = Path("/workspace/output") / f"helmet_check_{video.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "output_video.mp4"

    # Use yolov13 ultralytics ONLY when the user explicitly uses best.pt/best.engine (or .engine in general).
    wstr = str(person_weights)
    prefer_yolov13 = bool(
        (args.weights != "")
        or wstr.endswith(".engine")
        or ("/yolov13/" in wstr.replace("\\", "/"))
        or (Path(wstr).name in ("best.pt", "best.engine"))
    )
    YOLO = _import_ultralytics_yolo(prefer_yolov13=prefer_yolov13)
    shared_model = None
    if str(person_weights) == str(helmet_weights):
        shared_model = YOLO(str(person_weights))
        person_model = shared_model
        helmet_model = shared_model
    else:
        person_model = YOLO(str(person_weights))
        helmet_model = YOLO(str(helmet_weights))

    person_names_map = _names_to_id_map(getattr(person_model, "names", None))
    helmet_names_map = _names_to_id_map(getattr(helmet_model, "names", None))
    if bool(args.debug):
        print(f"[DEBUG] person_model.names={getattr(person_model, 'names', None)}")
        print(f"[DEBUG] helmet_model.names={getattr(helmet_model, 'names', None)}")

    # Resolve class IDs
    person_id = int(args.person_class_id)
    helmet_id = int(args.helmet_class_id)
    if person_id < 0:
        if "person" in person_names_map:
            person_id = int(person_names_map["person"])
    if helmet_id < 0:
        raw_names = getattr(helmet_model, "names", None)
        if isinstance(raw_names, (list, dict)) and len(raw_names) == 1:
            helmet_id = 0
        else:
            for key in ("helmet", "hardhat", "safety_helmet", "safety helmet", "head"):
                if key in helmet_names_map:
                    helmet_id = int(helmet_names_map[key])
                    break

    if person_id < 0 or helmet_id < 0:
        raise RuntimeError(
            "Could not auto-detect class ids from model.names. "
            f"person_names_map keys={sorted(list(person_names_map.keys()))[:50]} ... "
            f"helmet_names_map keys={sorted(list(helmet_names_map.keys()))[:50]} ... "
            "Please pass --person-class-id and --helmet-class-id explicitly."
        )

    use_tracking = bool(args.enable_tracking) or (not bool(args.no_tracking))
    person_tracker = None
    helmet_tracker = None
    if use_tracking:
        create_tracker = _import_bytetracker_create()
        person_tracker = create_tracker(
            track_high_thresh=0.5,
            track_low_thresh=0.3,
            new_track_thresh=0.5,
            track_buffer=30,
            match_thresh=0.8,
            fuse_score=True,
            persist=True,
        )
        helmet_tracker = create_tracker(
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
        raise RuntimeError(f"Failed to open video: {video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    start_s = float(args.start_seconds)
    end_s = float(args.end_seconds) if float(args.end_seconds) > 0 else None
    if start_s > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
    start_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)
    frame_idx = start_frame

    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps / max(1, int(args.skip_frames)),
        (W, H),
    )

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t_sec = float(frame_idx) / float(fps if fps > 1e-6 else 30.0)
            if end_s is not None and t_sec > end_s:
                break

            if (frame_idx - start_frame) % max(1, int(args.skip_frames)) != 0:
                frame_idx += 1
                continue

            person_dets: List[Tuple[float, float, float, float, float]] = []  # xyxy + conf
            helmet_dets: List[Tuple[float, float, float, float, float]] = []  # xyxy + conf

            if shared_model is not None:
                # Single-model mode: run ONCE and split by class_id (ignore gloves etc).
                conf_thr = float(min(float(args.person_conf), float(args.helmet_conf)))
                res = shared_model.predict(
                    source=frame,
                    imgsz=int(args.imgsz),
                    conf=conf_thr,
                    iou=float(args.iou),
                    classes=[int(person_id), int(helmet_id)],
                    verbose=False,
                )
                if res:
                    r0 = res[0]
                    boxes = getattr(r0, "boxes", None)
                    if boxes is not None and getattr(boxes, "xyxy", None) is not None:
                        xyxy = boxes.xyxy.cpu().numpy()
                        confs = boxes.conf.cpu().numpy() if getattr(boxes, "conf", None) is not None else None
                        clss = boxes.cls.cpu().numpy() if getattr(boxes, "cls", None) is not None else None
                        for i, (x1, y1, x2, y2) in enumerate(xyxy):
                            s = float(confs[i]) if confs is not None and i < len(confs) else 0.0
                            cid = int(clss[i]) if clss is not None and i < len(clss) else -1
                            if cid == int(person_id) and s >= float(args.person_conf):
                                person_dets.append((float(x1), float(y1), float(x2), float(y2), float(s)))
                            elif cid == int(helmet_id) and s >= float(args.helmet_conf):
                                helmet_dets.append((float(x1), float(y1), float(x2), float(y2), float(s)))
            else:
                # Two-model mode
                pres = person_model.predict(
                    source=frame,
                    imgsz=int(args.imgsz),
                    conf=float(args.person_conf),
                    iou=float(args.iou),
                    classes=[int(person_id)],
                    verbose=False,
                )
                hres = helmet_model.predict(
                    source=frame,
                    imgsz=int(args.imgsz),
                    conf=float(args.helmet_conf),
                    iou=float(args.iou),
                    classes=[int(helmet_id)],
                    verbose=False,
                )

                if pres:
                    r0 = pres[0]
                    boxes = getattr(r0, "boxes", None)
                    if boxes is not None and getattr(boxes, "xyxy", None) is not None:
                        xyxy = boxes.xyxy.cpu().numpy()
                        confs = boxes.conf.cpu().numpy() if getattr(boxes, "conf", None) is not None else None
                        for i, (x1, y1, x2, y2) in enumerate(xyxy):
                            s = float(confs[i]) if confs is not None and i < len(confs) else 0.0
                            person_dets.append((float(x1), float(y1), float(x2), float(y2), float(s)))

                if hres:
                    r0 = hres[0]
                    boxes = getattr(r0, "boxes", None)
                    if boxes is not None and getattr(boxes, "xyxy", None) is not None:
                        xyxy = boxes.xyxy.cpu().numpy()
                        confs = boxes.conf.cpu().numpy() if getattr(boxes, "conf", None) is not None else None
                        for i, (x1, y1, x2, y2) in enumerate(xyxy):
                            s = float(confs[i]) if confs is not None and i < len(confs) else 0.0
                            helmet_dets.append((float(x1), float(y1), float(x2), float(y2), float(s)))

            # Tracking (persons + helmets)
            person_tracks_np = np.empty((0, 7), dtype=np.float32)
            helmet_tracks_np = np.empty((0, 7), dtype=np.float32)
            if use_tracking and person_tracker is not None and helmet_tracker is not None:
                p_det_arr = (
                    np.asarray([[x1, y1, x2, y2, s, float(person_id)] for (x1, y1, x2, y2, s) in person_dets], dtype=np.float32)
                    if person_dets
                    else np.empty((0, 6), dtype=np.float32)
                )
                h_det_arr = (
                    np.asarray([[x1, y1, x2, y2, s, float(helmet_id)] for (x1, y1, x2, y2, s) in helmet_dets], dtype=np.float32)
                    if helmet_dets
                    else np.empty((0, 6), dtype=np.float32)
                )
                p_trk_out = person_tracker.update(p_det_arr)
                p_trk_arr = p_trk_out[0] if isinstance(p_trk_out, tuple) else p_trk_out
                person_tracks_np = (
                    np.asarray(p_trk_arr, dtype=np.float32) if p_trk_arr is not None else np.empty((0, 7), dtype=np.float32)
                )
                h_trk_out = helmet_tracker.update(h_det_arr)
                h_trk_arr = h_trk_out[0] if isinstance(h_trk_out, tuple) else h_trk_out
                helmet_tracks_np = (
                    np.asarray(h_trk_arr, dtype=np.float32) if h_trk_arr is not None else np.empty((0, 7), dtype=np.float32)
                )

            viz = frame.copy()

            # --- Helmet temporal filter (person-agnostic) ---
            HELMET_COL = (255, 200, 0)  # sky-blue (BGR)
            helmet_curr: List[Tuple[Tuple[float, float, float, float], float]] = []
            if use_tracking and helmet_tracks_np.size:
                for row in helmet_tracks_np.reshape((-1, helmet_tracks_np.shape[-1])):
                    if row.shape[0] < 7:
                        continue
                    x1, y1, x2, y2, score, _cls, _tid = row[:7]
                    helmet_curr.append(((float(x1), float(y1), float(x2), float(y2)), float(score)))
            else:
                for (x1, y1, x2, y2, s) in helmet_dets:
                    helmet_curr.append(((float(x1), float(y1), float(x2), float(y2)), float(s)))

            if "helmet_hist" not in locals():
                helmet_hist = deque(maxlen=max(0, int(args.helmet_temporal_window_frames) - 1))
            helmet_kept = _temporal_filter_helmets(
                helmet_curr,
                list(helmet_hist),
                iou_thr=float(args.helmet_temporal_iou),
                min_support=int(args.helmet_min_support),
                max_per_frame=int(args.helmet_max_per_frame),
            )
            helmet_hist.append(helmet_kept)

            # Optional: color-consistency filter (learn "is the true helmet white?")
            if bool(args.helmet_color_filter):
                if "helmet_color_ref" not in locals():
                    helmet_color_ref = {"samples": [], "locked_white": None}  # type: ignore[var-annotated]

                # Only learn from the primary kept bbox (typical case max_per_frame=1)
                primary_bb = helmet_kept[0][0] if helmet_kept else None
                if primary_bb is not None and helmet_color_ref["locked_white"] is None:
                    is_white = _helmet_is_white_hsv(
                        frame,
                        primary_bb,
                        s_max=float(args.helmet_white_s_max),
                        v_min=float(args.helmet_white_v_min),
                        white_frac_min=float(args.helmet_white_frac_min),
                    )
                    helmet_color_ref["samples"].append(bool(is_white))
                    max_n = int(max(1, args.helmet_color_ref_frames))
                    if len(helmet_color_ref["samples"]) >= max_n:
                        white_frac = float(np.mean(np.array(helmet_color_ref["samples"], dtype=np.float32)))
                        helmet_color_ref["locked_white"] = bool(white_frac >= float(args.helmet_color_ref_min_white_frac))

                # If reference is locked to WHITE, drop non-white helmets.
                if helmet_color_ref.get("locked_white", None) is True and helmet_kept:
                    filtered: List[Tuple[Tuple[float, float, float, float], float]] = []
                    for (bb, conf) in helmet_kept:
                        if _helmet_is_white_hsv(
                            frame,
                            bb,
                            s_max=float(args.helmet_white_s_max),
                            v_min=float(args.helmet_white_v_min),
                            white_frac_min=float(args.helmet_white_frac_min),
                        ):
                            filtered.append((bb, conf))
                    helmet_kept = filtered

            # Draw filtered helmets only
            for (bb, _conf) in helmet_kept:
                x1, y1, x2, y2 = bb
                cv2.rectangle(viz, (int(x1), int(y1)), (int(x2), int(y2)), HELMET_COL, 2)
                cv2.putText(
                    viz,
                    "HELMET",
                    (int(x1), max(0, int(y1) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    HELMET_COL,
                    2,
                    cv2.LINE_AA,
                )

            # --- Stable persons count for card (helmet is NOT person-based anymore) ---
            if "person_instances" not in locals():
                # pid -> (last_seen_t, bbox, hits, confirmed)
                person_instances: Dict[int, Tuple[float, Tuple[float, float, float, float], int, bool]] = {}
                next_pid = 1

            if use_tracking and person_tracks_np.size:
                hold_s = float(args.person_count_hold_seconds)
                merge_iou = float(args.person_merge_iou)
                confirm_frames = max(1, int(args.person_confirm_frames))
                second_confirm_frames = max(confirm_frames, int(args.second_person_confirm_frames))
                merge_center_frac = float(args.person_merge_center_dist_frac)
                merge_min_h_ratio = float(args.person_merge_min_height_ratio)
                second_min_dist = float(args.second_person_min_center_dist_frac_frame) * float(min(W, H))
                second_min_area = float(args.second_person_min_area_px2)

                stale_pids: List[int] = []
                for pid, (last_t, _bb, _hits, _conf) in person_instances.items():
                    if (float(t_sec) - float(last_t)) > hold_s:
                        stale_pids.append(int(pid))
                for pid in stale_pids:
                    person_instances.pop(int(pid), None)

                for row in person_tracks_np.reshape((-1, person_tracks_np.shape[-1])):
                    if row.shape[0] < 7:
                        continue
                    x1, y1, x2, y2 = row[:4]
                    bb = (float(x1), float(y1), float(x2), float(y2))
                    bw = max(1.0, bb[2] - bb[0])
                    bh = max(1.0, bb[3] - bb[1])
                    bcx = 0.5 * (bb[0] + bb[2])
                    bcy = 0.5 * (bb[1] + bb[3])

                    best_pid = None
                    best_iou = 0.0
                    best_dist = 1e18
                    for pid, (_lt, bb2, _hits, _conf) in person_instances.items():
                        iou = _iou_xyxy(bb, bb2)
                        cx2 = 0.5 * (bb2[0] + bb2[2])
                        cy2 = 0.5 * (bb2[1] + bb2[3])
                        dist = float(((bcx - cx2) ** 2 + (bcy - cy2) ** 2) ** 0.5)
                        if iou > best_iou:
                            best_iou = iou
                            best_pid = int(pid)
                            best_dist = dist
                        elif iou == best_iou and dist < best_dist:
                            best_pid = int(pid)
                            best_dist = dist

                    # Secondary merge condition for video stutter:
                    # If IoU is not high enough, still merge when centers are close and size is similar.
                    can_merge_by_center = False
                    if best_pid is not None:
                        _lt, bb2, _hits, _conf = person_instances[int(best_pid)]
                        h2 = max(1.0, bb2[3] - bb2[1])
                        h_ratio = min(bh, h2) / max(bh, h2)
                        dist_thr = merge_center_frac * max(bw, bh)
                        can_merge_by_center = (best_dist <= dist_thr) and (h_ratio >= merge_min_h_ratio)

                    if best_pid is not None and best_iou >= merge_iou:
                        last_t, _old_bb, hits, confirmed = person_instances[int(best_pid)]
                        hits = int(hits) + 1
                        if hits >= confirm_frames:
                            confirmed = True
                        person_instances[int(best_pid)] = (float(t_sec), bb, int(hits), bool(confirmed))
                    elif best_pid is not None and can_merge_by_center:
                        last_t, _old_bb, hits, confirmed = person_instances[int(best_pid)]
                        hits = int(hits) + 1
                        if hits >= confirm_frames:
                            confirmed = True
                        person_instances[int(best_pid)] = (float(t_sec), bb, int(hits), bool(confirmed))
                    else:
                        # Decide whether to create a NEW person.
                        # In single-person scenes, transient duplicates often appear near the existing person.
                        # We therefore gate creation of a *second* person with stricter requirements.
                        confirmed_centers = []
                        for (_lt, bbx, _h, confd) in person_instances.values():
                            if not bool(confd):
                                continue
                            cx = 0.5 * (bbx[0] + bbx[2])
                            cy = 0.5 * (bbx[1] + bbx[3])
                            confirmed_centers.append((float(cx), float(cy)))

                        area = float(bw * bh)
                        min_dist_to_confirmed = None
                        if confirmed_centers:
                            min_dist_to_confirmed = min(float(((bcx - cx) ** 2 + (bcy - cy) ** 2) ** 0.5) for (cx, cy) in confirmed_centers)

                        allow_new = True
                        # If we already have at least one confirmed person, only allow a "second person"
                        # when it is far enough and big enough.
                        if confirmed_centers:
                            allow_new = (min_dist_to_confirmed is not None and min_dist_to_confirmed >= second_min_dist and area >= second_min_area)

                        if allow_new:
                            hits = 1
                            # Make it harder for the second person to become confirmed.
                            need = second_confirm_frames if confirmed_centers else confirm_frames
                            confirmed = hits >= int(need)
                            person_instances[int(next_pid)] = (float(t_sec), bb, int(hits), bool(confirmed))
                            next_pid += 1
                        else:
                            # Drop this candidate instead of creating a new instance (prevents 2-person spikes).
                            pass

            if use_tracking:
                total_persons = int(sum(1 for (_t, _bb, _hits, confirmed) in person_instances.values() if bool(confirmed)))
            else:
                total_persons = int(len(person_dets))

            # --- Card latch (avoid flicker) ---
            if "last_card_vals" not in locals():
                last_card_vals = (0, 0)  # persons, helmets
                last_helmet_seen_t = -1e9
            helmet_cnt = int(len(helmet_kept))
            if helmet_cnt > 0:
                last_helmet_seen_t = float(t_sec)
            if helmet_cnt <= 0 and (float(t_sec) - float(last_helmet_seen_t)) <= float(args.helmet_hold_seconds):
                helmet_cnt = 1
            if total_persons > 0 or helmet_cnt > 0:
                last_card_vals = (int(total_persons), int(helmet_cnt))
            p2, h2 = last_card_vals
            viz = _draw_helmet_card(viz, total_persons=int(p2), helmet_count=int(h2))

            writer.write(viz)
            frame_idx += 1

    finally:
        cap.release()
        writer.release()

    print(f"[OK] Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


