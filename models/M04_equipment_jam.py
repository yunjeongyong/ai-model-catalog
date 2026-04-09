#!/usr/bin/env python3
"""
JAM (hand-in-ROI) indicator (RF-DETR + RTMPose).

Goal:
- Detect persons with RF-DETR TensorRT engine
- Estimate COCO-17 pose with RTMPose TensorRT engine
- Trigger WARNING if any hand (wrist keypoint) enters a polygon ROI loaded from JSON
- Overlay GIF indicator (bottom-left):
    - SAFE    -> Green Security Camera.gif
    - WARNING -> Sos animation.gif
- Draw a status card (top-right) similar style to run_invasion_indicator.py:
    Title: "JAM STATUS"
    Rows:  Person, State (SAFE/WARNING)

Defaults (as requested):
- Video:  /root/xaiva/video/human-accident_jam_rgb_1892_cctv3.mp4  (auto-remapped to /workspace/...)
- ROI:    /root/xaiva/output_seg/points_20260130_215812.json       (auto-remapped to /workspace/...)
- Engines: same as run_pose_falldown_indicator.py (RF-DETR + RTMPose)
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

DEFAULT_RFDETR_ENGINE = "/workspace/XIITotalEngine/engines/rfdetr_person_safety.engine"
DEFAULT_RTMPOSE_ENGINE = "/workspace/XIITotalEngine/engines/rtmpose-m.engine"

DEFAULT_VIDEO = "/root/xaiva/video/human-accident_jam_rgb_1892_cctv3.mp4"
DEFAULT_POLYGON_JSON = "/root/xaiva/output_seg/points_20260130_215812.json"

DEFAULT_SAFE_GIF = "/workspace/video/animation/Green Security Camera.gif"
DEFAULT_ALARM_GIF = "/workspace/video/animation/Sos animation.gif"


def _maybe_remap_root_xaiva_to_workspace(p: str) -> str:
    # Keep compatibility with Docker volume mount /root/xaiva -> /workspace
    if p.startswith("/root/xaiva/"):
        return "/workspace/" + p[len("/root/xaiva/") :]
    if p.startswith("/xaiva/"):
        return "/workspace/" + p[len("/xaiva/") :]
    return p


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


def _draw_jam_card(
    bgr: np.ndarray,
    *,
    total_persons: int,
    status_txt: str,
) -> np.ndarray:
    """
    Draw a top-right status card (PIL if available; fallback to OpenCV).
    Title: JAM STATUS
    Rows:  Person, Status
    """
    status_u = str(status_txt).strip().upper()
    is_alarm = status_u != "SAFE"
    if is_alarm:
        accent_rgba = (255, 90, 90, 255)  # red RGBA
        accent_bgr = (0, 0, 255)  # OpenCV BGR
    else:
        accent_rgba = (160, 220, 160, 255)  # green RGBA
        accent_bgr = (0, 255, 0)  # OpenCV BGR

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
        margin = 30
        card_x = int(max(0, w - card_w - margin))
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

        title = "JAM STATUS"
        _, title_h = _text_size(title, font_title)
        _, r1_h = _text_size("Person:", font_label)
        v1_w, v1_h = _text_size(str(int(total_persons)), font_value)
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
        draw.line((x0 + 20, div_y, x1 - 20, div_y), fill=(255, 255, 255, 180), width=2)

        r1_y0 = div_y + divider_gap_bottom
        draw.text((x0 + pad_x, r1_y0), "Person:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v1_w, r1_y0 - 4), f"{int(total_persons)}", font=font_value, fill=(255, 255, 255, 255))

        r2_y0 = r1_y0 + max(r1_h, v1_h) + row_gap
        draw.text((x0 + pad_x, r2_y0), "Status:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v2_w, r2_y0 - 4), v2_txt, font=font_value, fill=accent_rgba)

        out = Image.alpha_composite(base, overlay).convert("RGB")
        return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
    except Exception:
        out = bgr.copy()
        h, w = out.shape[:2]
        x0, y0 = max(0, w - 560 - 20), 20
        cv2.rectangle(out, (x0, y0), (x0 + 560, y0 + 150), (25, 35, 40), -1)
        cv2.putText(out, "JAM STATUS", (x0 + 20, y0 + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (230, 230, 230), 2)
        cv2.putText(out, f"Person: {int(total_persons)}", (x0 + 20, y0 + 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(out, f"Status: {status_u}", (x0 + 20, y0 + 130), cv2.FONT_HERSHEY_SIMPLEX, 0.9, accent_bgr, 2)
        return out


def _load_polygon_relative_lists(json_path: str, *, frame_w: int, frame_h: int) -> List[List[float]]:
    """
    Convert our point-selector JSON to a relative polygon list:
      [[x1_rel, y1_rel, x2_rel, y2_rel, ...], ...]
    Compatible with run_invasion_indicator.py behavior.
    """
    p = Path(_maybe_remap_root_xaiva_to_workspace(json_path))
    data = json.loads(p.read_text(encoding="utf-8"))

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
            xr = float(min(1.0, max(0.0, xr)))
            yr = float(min(1.0, max(0.0, yr)))
            rel.extend([xr, yr])
        if len(rel) >= 6:
            zones.append(rel)
    if not zones:
        raise ValueError(f"Polygon JSON produced empty polygons after conversion: {p}")
    return zones


def _zone_rel_to_contour(rel_coords: List[float], *, frame_w: int, frame_h: int) -> np.ndarray:
    a = np.array(rel_coords, dtype=np.float32).reshape((-1, 2))
    a[:, 0] *= float(frame_w)
    a[:, 1] *= float(frame_h)
    return a.astype(np.int32).reshape((-1, 1, 2))


def _point_in_any_contour(contours: list[np.ndarray], x: float, y: float) -> bool:
    for c in contours:
        if cv2.pointPolygonTest(c, (float(x), float(y)), False) >= 0:
            return True
    return False


def _iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    a_area = max(0.0, (ax2 - ax1)) * max(0.0, (ay2 - ay1))
    b_area = max(0.0, (bx2 - bx1)) * max(0.0, (by2 - by1))
    denom = a_area + b_area - inter
    return float(inter / denom) if denom > 1e-6 else 0.0


def _nms_xyxy(
    boxes: list[tuple[float, float, float, float]],
    scores: list[float],
    *,
    iou_thr: float,
) -> list[int]:
    """
    Greedy NMS. Returns indices to keep.
    """
    if not boxes:
        return []
    idxs = list(range(len(boxes)))
    idxs.sort(key=lambda i: float(scores[i] if i < len(scores) else 0.0), reverse=True)
    keep: list[int] = []
    for i in idxs:
        ok = True
        for j in keep:
            if _iou_xyxy(boxes[i], boxes[j]) >= float(iou_thr):
                ok = False
                break
        if ok:
            keep.append(i)
    return keep


class PoseSmoother:
    """Temporal EMA smoothing for pose keypoints to reduce skeleton jitter."""

    def __init__(self, alpha: float = 0.5, match_iou: float = 0.3):
        self.alpha = alpha
        self.match_iou = match_iou
        self._prev: list[tuple[tuple[float, float, float, float], np.ndarray, np.ndarray]] = []

    @staticmethod
    def _extract_kps(pose: dict) -> tuple[np.ndarray, np.ndarray]:
        kps = pose.get("keypoints", [])
        n = len(kps)
        xy = np.zeros((n, 2), dtype=np.float64)
        cf = np.zeros(n, dtype=np.float64)
        for i, kp in enumerate(kps):
            if isinstance(kp, dict):
                xy[i, 0] = float(kp.get("x", 0))
                xy[i, 1] = float(kp.get("y", 0))
                cf[i] = float(kp.get("confidence", 0))
        return xy, cf

    @staticmethod
    def _bbox_of(pose: dict, person: object) -> tuple[float, float, float, float]:
        if isinstance(person, dict):
            bb = person.get("bbox")
            if bb and len(bb) >= 4:
                return (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
        xy, cf = PoseSmoother._extract_kps(pose)
        valid = cf > 0.1
        if not valid.any():
            return (0.0, 0.0, 0.0, 0.0)
        pts = xy[valid]
        return (float(pts[:, 0].min()), float(pts[:, 1].min()),
                float(pts[:, 0].max()), float(pts[:, 1].max()))

    def smooth(self, poses: list, persons: list | None) -> list:
        if not poses:
            self._prev = []
            return poses

        persons_list = list(persons) if persons else []
        while len(persons_list) < len(poses):
            persons_list.append(None)

        results: list[dict] = []
        new_prev: list[tuple[tuple[float, float, float, float], np.ndarray, np.ndarray]] = []
        used: set[int] = set()

        for pose, person in zip(poses, persons_list):
            if not isinstance(pose, dict):
                results.append(pose)
                continue

            bbox = self._bbox_of(pose, person)
            xy, cf = self._extract_kps(pose)

            best_idx, best_iou_val = -1, self.match_iou
            for i, (pb, _pxy, _pcf) in enumerate(self._prev):
                if i in used:
                    continue
                v = _iou_xyxy(bbox, pb)
                if v > best_iou_val:
                    best_iou_val = v
                    best_idx = i

            if best_idx >= 0:
                used.add(best_idx)
                _, prev_xy, prev_cf = self._prev[best_idx]
                n = min(len(xy), len(prev_xy))
                smoothed = xy.copy()
                for j in range(n):
                    if cf[j] > 0.1 and prev_cf[j] > 0.1 and xy[j, 0] > 0 and xy[j, 1] > 0:
                        smoothed[j] = self.alpha * xy[j] + (1.0 - self.alpha) * prev_xy[j]
                xy = smoothed

            sp = dict(pose)
            orig_kps = pose.get("keypoints", [])
            new_kps = []
            for j, kp in enumerate(orig_kps):
                skp = dict(kp) if isinstance(kp, dict) else kp
                if isinstance(skp, dict) and j < len(xy):
                    skp["x"] = float(xy[j, 0])
                    skp["y"] = float(xy[j, 1])
                new_kps.append(skp)
            sp["keypoints"] = new_kps
            results.append(sp)
            new_prev.append((bbox, xy, cf))

        self._prev = new_prev
        return results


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


def _import_video_pose_detector():
    # Import from XIITotalEngine samples (same approach as run_pose_falldown_indicator.py)
    sys.path.insert(0, "/workspace/XIITotalEngine/samples/rfdetr_rtmpose_integration")
    from video_pose_detection import VideoPoseDetector  # type: ignore

    return VideoPoseDetector


def _wrist_points_from_pose(pose: dict) -> list[tuple[float, float, float, str]]:
    """
    Returns [(x, y, conf, name), ...] for wrists (COCO-17 indices 9,10).
    - left_wrist:  9
    - right_wrist: 10
    """
    kps = pose.get("keypoints") if isinstance(pose, dict) else None
    if not isinstance(kps, list) or len(kps) < 11:
        return []
    out: list[tuple[float, float, float, str]] = []
    for idx, name in ((9, "L"), (10, "R")):
        kp = kps[idx] if idx < len(kps) else None
        if not isinstance(kp, dict):
            continue
        x = float(kp.get("x", 0.0))
        y = float(kp.get("y", 0.0))
        c = float(kp.get("confidence", 0.0))
        out.append((x, y, c, name))
    return out


_COCO17_EDGES: list[tuple[int, int]] = [
    # head
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    # head -> shoulders (improves readability)
    (3, 5),
    (4, 6),
    # torso
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    # left arm
    (5, 7),
    (7, 9),
    # right arm
    (6, 8),
    (8, 10),
    # left leg
    (11, 13),
    (13, 15),
    # right leg
    (12, 14),
    (14, 16),
]


# Skeleton style (match run_yolo_pose_skeleton_with_conf_export.py)
_HEAD_KP_IDS = {0, 1, 2, 3, 4}
_UPPER_KP_IDS = {5, 6, 7, 8, 9, 10}
_LOWER_KP_IDS = {11, 12, 13, 14, 15, 16}

# OpenCV uses BGR
_COLOR_LINE = (0, 255, 255)  # yellow
_COLOR_HEAD = (255, 0, 0)  # blue
_COLOR_UPPER = (0, 255, 0)  # green
_COLOR_LOWER = (0, 0, 255)  # red


def _kp_color(kp_id: int) -> tuple[int, int, int]:
    if kp_id in _HEAD_KP_IDS:
        return _COLOR_HEAD
    if kp_id in _UPPER_KP_IDS:
        return _COLOR_UPPER
    if kp_id in _LOWER_KP_IDS:
        return _COLOR_LOWER
    return _COLOR_UPPER


def _draw_pose_skeleton(
    bgr: np.ndarray,
    pose: dict,
    *,
    kp_thr: float,
    contours: list[np.ndarray],
) -> None:
    """
    Draw COCO-17 skeleton on bgr (in-place).
    - Lines: yellow
    - Joints: head=blue, upper=green, lower=red
    """
    kps = pose.get("keypoints") if isinstance(pose, dict) else None
    if not isinstance(kps, list) or len(kps) < 17:
        return

    xy = np.zeros((len(kps), 2), dtype=np.float32)
    cf = np.zeros((len(kps),), dtype=np.float32)
    for i, kp in enumerate(kps):
        if not isinstance(kp, dict):
            continue
        xy[i, 0] = float(kp.get("x", 0.0))
        xy[i, 1] = float(kp.get("y", 0.0))
        cf[i] = float(kp.get("confidence", 0.0))

    def _valid(i: int) -> bool:
        return bool(i < xy.shape[0] and cf[i] >= kp_thr and xy[i, 0] > 0 and xy[i, 1] > 0)

    # Draw edges
    for a, b in _COCO17_EDGES:
        if not (_valid(a) and _valid(b)):
            continue
        x1, y1 = float(xy[a, 0]), float(xy[a, 1])
        x2, y2 = float(xy[b, 0]), float(xy[b, 1])
        cv2.line(bgr, (int(x1), int(y1)), (int(x2), int(y2)), _COLOR_LINE, 2, cv2.LINE_AA)

    # Draw joints
    for i in range(min(17, xy.shape[0])):
        if not _valid(i):
            continue
        x, y = float(xy[i, 0]), float(xy[i, 1])
        base_col = _kp_color(int(i))
        cv2.circle(bgr, (int(x), int(y)), 4, base_col, -1, cv2.LINE_AA)


def main() -> int:
    ap = argparse.ArgumentParser(description="JAM indicator: alarm if hand enters ROI polygon (RF-DETR + RTMPose)")
    ap.add_argument("--rfdetr-engine", type=str, default=DEFAULT_RFDETR_ENGINE)
    ap.add_argument("--rtmpose-engine", type=str, default=DEFAULT_RTMPOSE_ENGINE)
    ap.add_argument("--video", type=str, default=DEFAULT_VIDEO)
    ap.add_argument("--polygon-json", type=str, default=DEFAULT_POLYGON_JSON)
    ap.add_argument("--output-dir", type=str, default="")

    # Time range
    ap.add_argument("--start-seconds", type=float, default=0.0, help="Start processing from this timestamp (seconds)")
    ap.add_argument("--end-seconds", type=float, default=0.0, help="End processing at this timestamp (seconds, 0=until end)")
    ap.add_argument("--skip-frames", type=int, default=1, help="Process every Nth frame (default 1=all)")
    ap.add_argument("--batch-size", type=int, default=8, help="Batch size for VideoPoseDetector")

    # Hand-in-ROI logic
    ap.add_argument("--kp-conf", type=float, default=0.4, help="Wrist keypoint confidence threshold")
    ap.add_argument("--alarm-hold-seconds", type=float, default=3.0, help="Keep WARNING for at least N seconds after trigger")
    ap.add_argument("--person-nms-iou", type=float, default=0.60, help="NMS IoU for person box de-dup (stabilizes person count)")
    ap.add_argument(
        "--ui-max-persons",
        type=int,
        default=1,
        help="Clamp UI person count to this max (default: 1 to avoid spurious double-count; set 0 to disable)",
    )
    ap.add_argument(
        "--person-count-hold-seconds",
        type=float,
        default=2.0,
        help="If person detection disappears briefly, keep UI person count non-zero for this long (seconds)",
    )

    # GIF indicator (bottom-left)
    ap.add_argument("--safe-gif", type=str, default=DEFAULT_SAFE_GIF)
    ap.add_argument("--alarm-gif", type=str, default=DEFAULT_ALARM_GIF)
    ap.add_argument("--gif-size", type=int, default=240)
    ap.add_argument("--alarm-gif-mult", type=float, default=1.35, help="Scale alarm GIF size by this factor (SAFE uses --gif-size)")
    ap.add_argument("--gif-margin", type=int, default=15)
    ap.add_argument("--gif-fps", type=float, default=25.0)

    # Visualization
    ap.add_argument("--polygon-alpha", type=float, default=0.12)
    ap.add_argument("--no-polygon", action="store_true")
    ap.add_argument("--no-skeleton", action="store_true", help="Disable skeleton drawing (default draws skeleton only)")
    ap.add_argument("--draw-hands", action="store_true", help="Draw wrist labels (L/R) for debugging")
    ap.add_argument("--draw-boxes", action="store_true", help="Draw person boxes (optional; default off)")
    ap.add_argument("--smooth-alpha", type=float, default=0.5,
                    help="EMA alpha for keypoint smoothing (0=max smooth, 1=no smooth; default 0.5)")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    rfdetr_engine = Path(_maybe_remap_root_xaiva_to_workspace(args.rfdetr_engine))
    rtmpose_engine = Path(_maybe_remap_root_xaiva_to_workspace(args.rtmpose_engine))
    video = Path(_maybe_remap_root_xaiva_to_workspace(args.video))
    polygon_json = Path(_maybe_remap_root_xaiva_to_workspace(args.polygon_json))
    if not rfdetr_engine.exists():
        raise FileNotFoundError(rfdetr_engine)
    if not rtmpose_engine.exists():
        raise FileNotFoundError(rtmpose_engine)
    if not video.exists():
        raise FileNotFoundError(video)
    if not polygon_json.exists():
        raise FileNotFoundError(polygon_json)

    out_dir = Path(_maybe_remap_root_xaiva_to_workspace(args.output_dir)) if args.output_dir else None
    if out_dir is None:
        out_dir = Path("/workspace/output") / f"jam_hand_{video.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "output_video.mp4"

    logger = logging.getLogger("run_pose_hand_polygon_jam_indicator")
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(h)
    logger.setLevel(logging.DEBUG if bool(args.debug) else logging.INFO)

    safe_gif = GifIndicator(args.safe_gif, fps=float(args.gif_fps))
    alarm_gif = GifIndicator(args.alarm_gif, fps=float(args.gif_fps))

    VideoPoseDetector = _import_video_pose_detector()
    det = VideoPoseDetector(str(rfdetr_engine), str(rtmpose_engine), batch_size=int(args.batch_size))
    smoother = PoseSmoother(alpha=float(args.smooth_alpha))

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    start_s = float(args.start_seconds)
    end_s: Optional[float] = float(args.end_seconds) if float(args.end_seconds) > 0 else None
    if end_s is not None and end_s <= start_s:
        raise ValueError("--end-seconds must be > --start-seconds (or 0 to disable)")

    # Seek start
    if start_s > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
    start_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)

    processed_fps = fps / max(1, int(args.skip_frames))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), processed_fps, (W, H))

    # Load ROI polygons (convert to contours in current frame size)
    zone_list_rel = _load_polygon_relative_lists(str(polygon_json), frame_w=W, frame_h=H)
    contours = [_zone_rel_to_contour(z, frame_w=W, frame_h=H) for z in zone_list_rel]

    last_alarm_t = -1e9
    last_person_seen_t = -1e9
    latched_person_count = 0
    frame_idx = start_frame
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

            persons = det.rf_detr.detect(frame)
            poses = det.rtmpose.estimate(frame, persons)
            poses = smoother.smooth(poses, persons)

            # Person count for UI
            person_boxes: list[tuple[float, float, float, float]] = []
            person_scores: list[float] = []
            for p in persons or []:
                bb = p.get("bbox") if isinstance(p, dict) else None
                if not bb or len(bb) < 4:
                    continue
                x1, y1, x2, y2 = map(float, bb[:4])
                person_boxes.append((x1, y1, x2, y2))
                person_scores.append(float(p.get("confidence", 1.0)) if isinstance(p, dict) else 1.0)

            # De-dup for UI count (RF-DETR can output duplicate boxes for one person)
            keep = _nms_xyxy(person_boxes, person_scores, iou_thr=float(args.person_nms_iou))
            person_boxes_nms = [person_boxes[i] for i in keep]
            # UI person count: for this JAM use-case we want stable 0/1 based on bbox presence,
            # with a short hold so it doesn't drop to 0 immediately on brief misses.
            det_present = len(person_boxes_nms) > 0
            if det_present:
                last_person_seen_t = t_sec
                latched_person_count = 1
            else:
                if (t_sec - last_person_seen_t) > float(args.person_count_hold_seconds):
                    latched_person_count = 0

            ui_persons = int(latched_person_count)
            if int(args.ui_max_persons) > 0:
                ui_persons = int(min(ui_persons, int(args.ui_max_persons)))

            # Hand-in-ROI detection
            hand_inside = False
            kp_thr = float(args.kp_conf)
            for pose in poses or []:
                if not isinstance(pose, dict):
                    continue
                for x, y, c, _name in _wrist_points_from_pose(pose):
                    if c < kp_thr or x <= 0 or y <= 0:
                        continue
                    if _point_in_any_contour(contours, x, y):
                        hand_inside = True
                        break
                if hand_inside:
                    break

            if hand_inside:
                last_alarm_t = t_sec
                if args.debug:
                    logger.info(f"[JAM] t={t_sec:.2f}s hand_in_roi=1 persons={ui_persons}")

            alarm_on = (t_sec - last_alarm_t) <= float(args.alarm_hold_seconds) and last_alarm_t > -1e8
            status_txt = ("JAM DETECTED" if alarm_on else "SAFE")

            viz = frame.copy()

            # Draw polygon ROI (translucent red)
            if not bool(args.no_polygon) and contours:
                alpha = float(args.polygon_alpha)
                alpha = float(min(0.95, max(0.0, alpha)))
                if alpha > 0:
                    overlay = viz.copy()
                    cv2.fillPoly(overlay, contours, (0, 0, 255))
                    viz = cv2.addWeighted(overlay, alpha, viz, 1.0 - alpha, 0)
                cv2.polylines(viz, contours, isClosed=True, color=(0, 0, 255), thickness=2)

            # Draw skeleton only (default). No bbox unless explicitly enabled.
            if not bool(args.no_skeleton):
                for pose in poses or []:
                    if not isinstance(pose, dict):
                        continue
                    _draw_pose_skeleton(viz, pose, kp_thr=kp_thr, contours=contours)

            # Optional: draw person boxes
            if bool(args.draw_boxes):
                for x1, y1, x2, y2 in person_boxes_nms:
                    cv2.rectangle(viz, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)

            # Optional: draw wrists
            if bool(args.draw_hands):
                for pose in poses or []:
                    if not isinstance(pose, dict):
                        continue
                    for x, y, c, name in _wrist_points_from_pose(pose):
                        if c < kp_thr or x <= 0 or y <= 0:
                            continue
                        inside = _point_in_any_contour(contours, x, y)
                        col = (0, 0, 255) if inside else (0, 255, 0)
                        cv2.putText(viz, name, (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

            # Top-right card: JAM STATUS / Persons / State
            viz = _draw_jam_card(viz, total_persons=ui_persons, status_txt=status_txt)

            # Bottom-left GIF indicator
            safe_size = int(args.gif_size)
            alarm_size = int(max(1, round(float(args.gif_size) * float(args.alarm_gif_mult))))
            size = alarm_size if alarm_on else safe_size
            icon = (alarm_gif if alarm_on else safe_gif).render(t_seconds=t_sec, size=size)
            _overlay_bgra(viz, icon, int(args.gif_margin), int(H - int(size) - int(args.gif_margin)))

            writer.write(viz)
            frame_idx += 1

    finally:
        cap.release()
        writer.release()

    _reencode_h264(out_path, processed_fps)
    print(f"[OK] Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


