#!/usr/bin/env python3
"""
Forklift-Person Collision Risk Indicator (M-30) v2 — SAM3 + YOLO.

SAM3  → forklift detection (text prompt)
YOLO  → person detection + ByteTrack tracking

Collision risk based on: forklift movement, forward cone, approach speed,
perspective-corrected distance, and sustained proximity duration.

Minimal UI: yellow forklift bbox, green→yellow→red person bbox,
distance line, small status text.
"""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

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
# SAM3 Detector (unchanged)
# ---------------------------------------------------------------------------

class Sam3Detector:
    def __init__(self, checkpoint_path: str, sam3_lib_path: str, conf_th: float = 0.3):
        sys.path.insert(0, sam3_lib_path)
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        print("[SAM3] Loading model...")
        t0 = time.time()
        self._model = build_sam3_image_model(
            checkpoint_path=checkpoint_path, load_from_HF=False
        )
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
# Bbox helpers
# ---------------------------------------------------------------------------

def _bottom_center(box: tuple) -> tuple[float, float]:
    x1, y1, x2, y2 = box[:4]
    return ((x1 + x2) / 2.0, float(y2))


def _bbox_center(box: tuple) -> tuple[float, float]:
    x1, y1, x2, y2 = box[:4]
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _foot_distance(a: tuple, b: tuple) -> float:
    ax, ay = _bottom_center(a)
    bx, by = _bottom_center(b)
    return float(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5)


def _center_inside_box(cx: int, cy: int, box: tuple) -> bool:
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


def _bbox_area(b: tuple) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def _perspective_scale(foot_y: float, frame_h: int) -> float:
    """Very mild perspective correction.
    Returns multiplier in [1.0, ~1.3] range to avoid over-correction."""
    ratio = max(0.4, foot_y / frame_h)
    return (1.0 / ratio) ** 0.2


class BboxSmoother:
    def __init__(self, alpha: float = 0.5, max_gap: int = 5):
        self._alpha = alpha
        self._max_gap = max_gap
        self._tracks: dict[int, dict] = {}
        self._next_id = 0

    def update(self, boxes: list[tuple]) -> list[tuple]:
        used = set()
        result = []

        for box in boxes:
            x1, y1, x2, y2 = box[:4]
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            best_tid, best_dist = -1, 1e9
            for tid, t in self._tracks.items():
                if tid in used:
                    continue
                d = abs(cx - t["cx"]) + abs(cy - t["cy"])
                if d < best_dist:
                    best_dist, best_tid = d, tid

            a = self._alpha
            if best_tid >= 0 and best_dist < 200:
                t = self._tracks[best_tid]
                sx1 = a * x1 + (1 - a) * t["x1"]
                sy1 = a * y1 + (1 - a) * t["y1"]
                sx2 = a * x2 + (1 - a) * t["x2"]
                sy2 = a * y2 + (1 - a) * t["y2"]
                t.update(x1=sx1, y1=sy1, x2=sx2, y2=sy2,
                         cx=(sx1 + sx2) / 2, cy=(sy1 + sy2) / 2, miss=0)
                used.add(best_tid)
                result.append((int(sx1), int(sy1), int(sx2), int(sy2)) + box[4:])
            else:
                tid = self._next_id
                self._next_id += 1
                self._tracks[tid] = dict(x1=x1, y1=y1, x2=x2, y2=y2,
                                         cx=cx, cy=cy, miss=0)
                used.add(tid)
                result.append(box)

        for tid in list(self._tracks):
            if tid not in used:
                self._tracks[tid]["miss"] += 1
                if self._tracks[tid]["miss"] <= self._max_gap:
                    t = self._tracks[tid]
                    result.append((int(t["x1"]), int(t["y1"]),
                                   int(t["x2"]), int(t["y2"]), 0.0))
                elif self._tracks[tid]["miss"] > self._max_gap * 2:
                    del self._tracks[tid]

        return result


# ---------------------------------------------------------------------------
# ForkliftTracker — movement & direction estimation
# ---------------------------------------------------------------------------

class ForkliftTracker:
    """Tracks forklift center position over time → velocity, direction, moving state."""

    def __init__(self, fps: float, history_sec: float = 1.0):
        self._fps = fps
        self._max_history = max(2, int(fps * history_sec))
        self._positions: deque[tuple[float, float, float]] = deque(maxlen=self._max_history)

    def update(self, cx: float, cy: float, t_sec: float):
        self._positions.append((cx, cy, t_sec))

    def get_velocity(self) -> tuple[float, float]:
        """Returns (vx, vy) in px/sec."""
        if len(self._positions) < 2:
            return (0.0, 0.0)
        window = min(len(self._positions), max(2, int(self._fps * 0.4)))
        pts = list(self._positions)[-window:]
        dx = pts[-1][0] - pts[0][0]
        dy = pts[-1][1] - pts[0][1]
        dt = pts[-1][2] - pts[0][2]
        if dt < 0.01:
            return (0.0, 0.0)
        return (dx / dt, dy / dt)

    def get_speed(self) -> float:
        vx, vy = self.get_velocity()
        return (vx ** 2 + vy ** 2) ** 0.5

    def is_moving(self, threshold: float = 20.0) -> bool:
        return self.get_speed() > threshold

    def get_forward_direction(self) -> tuple[float, float] | None:
        """Normalized forward direction, or None if stationary."""
        vx, vy = self.get_velocity()
        speed = (vx ** 2 + vy ** 2) ** 0.5
        if speed < 8.0:
            return None
        return (vx / speed, vy / speed)


# ---------------------------------------------------------------------------
# ProximityTracker — sustained proximity duration per person
# ---------------------------------------------------------------------------

class ProximityTracker:
    """Tracks per-person risk accumulation over time. Requires sustained proximity."""

    def __init__(self, fps: float, danger_hold_sec: float = 0.5, warning_hold_sec: float = 0.3):
        self._fps = fps
        self._min_danger_frames = max(1, int(fps * danger_hold_sec))
        self._min_warning_frames = max(1, int(fps * warning_hold_sec))
        self._states: dict[int, dict] = {}

    def update(self, tid: int, raw_state: str, frame_idx: int):
        if tid not in self._states:
            self._states[tid] = {"danger": 0, "warning": 0, "last_seen": frame_idx}

        s = self._states[tid]
        s["last_seen"] = frame_idx

        if raw_state == "DANGER":
            s["danger"] += 1
            s["warning"] += 1
        elif raw_state == "WARNING":
            s["danger"] = max(0, s["danger"] - 1)
            s["warning"] += 1
        else:
            s["danger"] = max(0, s["danger"] - 2)
            s["warning"] = max(0, s["warning"] - 2)

    def get_state(self, tid: int) -> str:
        if tid not in self._states:
            return "SAFE"
        s = self._states[tid]
        if s["danger"] >= self._min_danger_frames:
            return "DANGER"
        if s["warning"] >= self._min_warning_frames:
            return "WARNING"
        return "SAFE"

    def cleanup(self, frame_idx: int, max_gap: int = 60):
        for tid in list(self._states):
            if frame_idx - self._states[tid]["last_seen"] > max_gap:
                del self._states[tid]


# ---------------------------------------------------------------------------
# Forward cone check
# ---------------------------------------------------------------------------

def _is_in_forward_cone(forklift_center: tuple, forward_dir: tuple | None,
                        person_center: tuple, cone_half_angle: float = 60.0) -> bool:
    """Check if person is within the forward cone of the forklift's travel direction."""
    if forward_dir is None:
        return False
    dx = person_center[0] - forklift_center[0]
    dy = person_center[1] - forklift_center[1]
    dist = (dx ** 2 + dy ** 2) ** 0.5
    if dist < 1.0:
        return True
    cos_angle = (dx * forward_dir[0] + dy * forward_dir[1]) / dist
    return cos_angle > math.cos(math.radians(cone_half_angle))


# ---------------------------------------------------------------------------
# Minimal status UI
# ---------------------------------------------------------------------------

def _draw_status_card(bgr: np.ndarray, *, status: str, min_dist: float,
                      forklift_count: int, person_count: int,
                      fl_moving: bool) -> np.ndarray:
    """Status card similar to M-16 style — clear, readable panel."""
    from PIL import Image, ImageDraw, ImageFont

    h, w = bgr.shape[:2]
    base = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    try:
        ft_title = ImageFont.truetype(_FONT_BOLD, 26)
        ft_label = ImageFont.truetype(_FONT_REG, 20)
        ft_value = ImageFont.truetype(_FONT_BOLD, 22)
    except Exception:
        ft_title = ft_label = ft_value = ImageFont.load_default()

    color_map = {
        "SAFE": (100, 220, 100, 255),
        "WARNING": (255, 200, 60, 255),
        "DANGER": (255, 80, 80, 255),
    }
    status_color = color_map.get(status, (200, 200, 200, 255))

    cx, cy = 15, 15
    cw, ch = 520, 210
    pad = 18

    try:
        draw.rounded_rectangle((cx, cy, cx + cw, cy + ch), radius=10,
                               fill=(20, 30, 35, 190))
    except Exception:
        draw.rectangle((cx, cy, cx + cw, cy + ch), fill=(20, 30, 35, 190))

    title = "FORKLIFT COLLISION MONITOR"
    draw.text((cx + pad, cy + pad), title, font=ft_title, fill=(230, 230, 230, 255))

    div_y = cy + pad + 36
    draw.line((cx + 14, div_y, cx + cw - 14, div_y), fill=(255, 255, 255, 100), width=1)

    dist_str = f"{min_dist:.0f}px" if min_dist < 9999 else "N/A"
    moving_str = "Moving" if fl_moving else "Stopped"

    rows = [
        ("Status:", status.upper(), status_color),
        ("Forklift:", f"{forklift_count}  ({moving_str})", (180, 220, 255, 255)),
        ("Person:", str(person_count), (200, 200, 200, 255)),
        ("Min Distance:", dist_str,
         status_color if status != "SAFE" else (160, 160, 160, 255)),
    ]

    ry = div_y + 8
    for label, val, color in rows:
        draw.text((cx + pad, ry), label, font=ft_label, fill=(180, 180, 180, 255))
        vbox = draw.textbbox((0, 0), val, font=ft_value)
        vw = vbox[2] - vbox[0]
        draw.text((cx + cw - pad - vw, ry - 1), val, font=ft_value, fill=color)
        ry += 32

    out = Image.alpha_composite(base, overlay).convert("RGB")
    return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# Re-encode
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Forklift-Person Collision Risk (M-30) v2 — SAM3+YOLO")
    ap.add_argument("--video", required=True)
    ap.add_argument("--out-dir", default="/raid/DATA/yyj/yyj/aimodels/delivery/videos")
    ap.add_argument("--out-name", default="")

    ap.add_argument("--sam3-lib", default="/raid/DATA/yyj/yyj/detection_task/third_party/sam3")
    ap.add_argument("--sam3-ckpt", default="/raid/DATA/yyj/yyj/detection_task/models/sam3/sam3.pt")
    ap.add_argument("--sam3-conf", type=float, default=0.40)
    ap.add_argument("--sam3-every", type=int, default=4,
                    help="Run SAM3 every N frames (others reuse last result)")

    ap.add_argument("--yolo-weights", default="/raid/DATA/yyj/yyj/aimodels/models/yolov12l.pt")
    ap.add_argument("--yolo-conf", type=float, default=0.10)

    ap.add_argument("--danger-distance", type=float, default=250.0,
                    help="Perspective-corrected foot-distance for DANGER")
    ap.add_argument("--warning-distance", type=float, default=450.0,
                    help="Perspective-corrected foot-distance for WARNING")
    ap.add_argument("--max-foot-y-gap", type=float, default=250.0,
                    help="Max foot-y difference to consider same depth plane")
    ap.add_argument("--cone-angle", type=float, default=65.0,
                    help="Forward cone half-angle in degrees")
    ap.add_argument("--sustained-danger-sec", type=float, default=0.5,
                    help="Seconds of sustained proximity for DANGER")
    ap.add_argument("--sustained-warning-sec", type=float, default=0.3,
                    help="Seconds of sustained proximity for WARNING")
    ap.add_argument("--forklift-moving-threshold", type=float, default=20.0,
                    help="Minimum px/sec speed to consider forklift moving")

    args = ap.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = args.out_name or f"collision_M30_{video_path.stem}.mp4"
    out_path = out_dir / out_name

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # --- Load models ---
    sam3 = Sam3Detector(args.sam3_ckpt, args.sam3_lib, conf_th=args.sam3_conf)

    from ultralytics import YOLO
    yolo = YOLO(args.yolo_weights)
    print(f"[YOLO] Loaded {args.yolo_weights}")

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create VideoWriter: {out_path}")

    # --- State ---
    operator_ids: set[int] = set()
    known_ids: set[int] = set()
    frame_idx = 0
    last_sam3_forklifts: list[tuple] = []
    prev_sam3_forklifts: list[tuple] = []
    forklift_miss_count = 0
    FORKLIFT_HOLD_FRAMES = 6
    MIN_BBOX_AREA = 3000
    forklift_smoother = BboxSmoother(alpha=0.5, max_gap=8)
    person_track_hits: dict[int, int] = {}
    person_track_miss: dict[int, int] = {}
    PERSON_MIN_HITS = 5
    PERSON_MAX_MISS = 3

    forklift_tracker = ForkliftTracker(fps)
    proximity_tracker = ProximityTracker(fps,
                                         danger_hold_sec=args.sustained_danger_sec,
                                         warning_hold_sec=args.sustained_warning_sec)

    # Per-person distance history for approach detection
    person_dist_history: dict[int, deque] = {}

    print(f"[INFO] Video: {video_path.name} ({W}x{H} @ {fps:.1f}fps, {total_frames} frames)")
    print(f"[INFO] SAM3 every {args.sam3_every} frames, conf >= {args.sam3_conf}")
    print(f"[INFO] YOLO person conf >= {args.yolo_conf}")
    print(f"[INFO] Danger dist: {args.danger_distance}px, Warning: {args.warning_distance}px")
    print(f"[INFO] Cone angle: {args.cone_angle}°, Moving threshold: {args.forklift_moving_threshold}px/s")
    print(f"[INFO] Output: {out_path}")

    t_start = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t_sec = frame_idx / max(fps, 1e-6)

            # --- SAM3: forklift detection with temporal smoothing ---
            if frame_idx % args.sam3_every == 0:
                sam3_t0 = time.time()
                sam3_result = sam3.detect(frame, {"forklift": "forklift"})
                new_forklifts = sam3_result.get("forklift", [])
                sam3_dt = time.time() - sam3_t0

                if len(new_forklifts) > 0:
                    last_sam3_forklifts = new_forklifts
                    prev_sam3_forklifts = new_forklifts
                    forklift_miss_count = 0
                else:
                    forklift_miss_count += 1
                    if forklift_miss_count <= FORKLIFT_HOLD_FRAMES:
                        last_sam3_forklifts = prev_sam3_forklifts
                    else:
                        last_sam3_forklifts = []
                        prev_sam3_forklifts = []

                if frame_idx % (args.sam3_every * 5) == 0:
                    print(f"  [SAM3] f{frame_idx} t={t_sec:.1f}s  "
                          f"forklift={len(last_sam3_forklifts)}  ({sam3_dt:.1f}s)")

            forklifts_raw = [f for f in last_sam3_forklifts if _bbox_area(f) >= MIN_BBOX_AREA]
            forklifts = forklift_smoother.update(forklifts_raw)

            # --- YOLO: person detection + ByteTrack ---
            yolo_results = yolo.track(frame, persist=True, tracker="bytetrack.yaml",
                                      conf=args.yolo_conf, verbose=False)
            persons: list[tuple[int, int, int, int, float, int]] = []
            for r in yolo_results:
                if r.boxes is None or r.boxes.id is None:
                    continue
                for i, box in enumerate(r.boxes):
                    cls_id = int(box.cls[0])
                    if cls_id == 0:
                        conf = float(box.conf[0])
                        track_id = int(r.boxes.id[i])
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        if _bbox_area((x1, y1, x2, y2)) >= MIN_BBOX_AREA:
                            persons.append((x1, y1, x2, y2, conf, track_id))

            # --- Person stability filter ---
            seen_tids = {p[5] for p in persons}
            for tid in seen_tids:
                person_track_hits[tid] = person_track_hits.get(tid, 0) + 1
                person_track_miss[tid] = 0
            for tid in list(person_track_miss):
                if tid not in seen_tids:
                    person_track_miss[tid] = person_track_miss.get(tid, 0) + 1
                    if person_track_miss[tid] > PERSON_MAX_MISS:
                        person_track_hits.pop(tid, None)
                        person_track_miss.pop(tid, None)
            stable_tids = {tid for tid, h in person_track_hits.items() if h >= PERSON_MIN_HITS}

            # --- Operator identification ---
            # Only identify operators during the first 1.5s AND limit to 1 per forklift.
            # Use the upper-center 40% of forklift bbox (cab area) to avoid
            # tagging nearby pedestrians who overlap the large SAM3 bbox.
            MAX_OPERATORS = 1
            OPERATOR_WINDOW_SEC = 1.5
            if t_sec <= OPERATOR_WINDOW_SEC and len(operator_ids) < MAX_OPERATORS:
                for px1, py1, px2, py2, _, tid in persons:
                    if tid in operator_ids or tid in known_ids:
                        continue
                    known_ids.add(tid)
                    pcx, pcy = (px1 + px2) // 2, (py1 + py2) // 2
                    for fx1, fy1, fx2, fy2, *_ in forklifts:
                        cab_y1 = fy1
                        cab_y2 = fy1 + int((fy2 - fy1) * 0.5)
                        cab_x1 = fx1 + int((fx2 - fx1) * 0.2)
                        cab_x2 = fx2 - int((fx2 - fx1) * 0.2)
                        if cab_x1 <= pcx <= cab_x2 and cab_y1 <= pcy <= cab_y2:
                            operator_ids.add(tid)
                            print(f"[OPERATOR] Frame {frame_idx} t={t_sec:.2f}s | Track {tid}")
                            break
            else:
                for px1, py1, px2, py2, _, tid in persons:
                    known_ids.add(tid)

            # --- Pick the main forklift (largest area, exclude leftmost static one) ---
            show_forklift_fi = -1
            if forklifts:
                if len(forklifts) >= 2:
                    leftmost_fi = min(range(len(forklifts)), key=lambda i: forklifts[i][0])
                    candidates = [(fi, fb) for fi, fb in enumerate(forklifts) if fi != leftmost_fi]
                    if candidates:
                        show_forklift_fi = max(candidates, key=lambda x: _bbox_area(x[1]))[0]
                    else:
                        show_forklift_fi = 0
                else:
                    show_forklift_fi = 0

            # --- Update forklift tracker ---
            if show_forklift_fi >= 0:
                fcx, fcy = _bbox_center(forklifts[show_forklift_fi])
                forklift_tracker.update(fcx, fcy, t_sec)

            fl_moving = forklift_tracker.is_moving(args.forklift_moving_threshold)
            fl_dir = forklift_tracker.get_forward_direction()
            fl_speed = forklift_tracker.get_speed()

            # ---------------------------------------------------------------
            # Collision risk assessment per person
            # ---------------------------------------------------------------
            per_person_risk: dict[int, dict] = {}
            global_min_dist = 99999.0

            if show_forklift_fi >= 0:
                fbox = forklifts[show_forklift_fi]
                _, f_foot_y = _bottom_center(fbox)
                f_center = _bbox_center(fbox)

                for pi, pdata in enumerate(persons):
                    px1, py1, px2, py2, _, tid = pdata
                    if tid in operator_ids:
                        continue
                    if tid not in stable_tids:
                        continue

                    _, p_foot_y = _bottom_center((px1, py1, px2, py2))
                    if abs(f_foot_y - p_foot_y) > args.max_foot_y_gap:
                        proximity_tracker.update(tid, "SAFE", frame_idx)
                        continue

                    raw_dist = _foot_distance(fbox, (px1, py1, px2, py2))

                    persp = _perspective_scale(max(f_foot_y, p_foot_y), H)
                    corrected_dist = raw_dist * min(persp, 3.0)

                    # Track distance history for approach detection
                    if tid not in person_dist_history:
                        person_dist_history[tid] = deque(maxlen=max(2, int(fps * 0.8)))
                    person_dist_history[tid].append(corrected_dist)

                    approaching = False
                    if len(person_dist_history[tid]) >= 3:
                        dists = list(person_dist_history[tid])
                        avg_first = sum(dists[:len(dists) // 2]) / max(1, len(dists) // 2)
                        avg_second = sum(dists[len(dists) // 2:]) / max(1, len(dists) - len(dists) // 2)
                        approaching = avg_second < avg_first - 5.0

                    p_center = _bbox_center((px1, py1, px2, py2))
                    in_cone = _is_in_forward_cone(f_center, fl_dir, p_center, args.cone_angle)

                    # --- Risk classification ---
                    raw_state = "SAFE"

                    if corrected_dist <= args.danger_distance:
                        if fl_moving:
                            raw_state = "DANGER"
                        else:
                            raw_state = "WARNING"
                    elif corrected_dist <= args.warning_distance:
                        if fl_moving and (in_cone or approaching):
                            raw_state = "DANGER"
                        elif fl_moving or approaching:
                            raw_state = "WARNING"
                        elif corrected_dist <= args.warning_distance * 0.6:
                            raw_state = "WARNING"
                        else:
                            raw_state = "SAFE"
                    else:
                        raw_state = "SAFE"

                    if not fl_moving and raw_state == "DANGER":
                        raw_state = "WARNING"

                    proximity_tracker.update(tid, raw_state, frame_idx)
                    final_state = proximity_tracker.get_state(tid)

                    if frame_idx % int(fps) == 0 and corrected_dist < 600:
                        print(f"  [RISK] t={t_sec:.1f}s tid={tid} raw={raw_dist:.0f} "
                              f"corr={corrected_dist:.0f} persp={persp:.2f} "
                              f"moving={fl_moving} cone={in_cone} appr={approaching} "
                              f"raw_st={raw_state} final={final_state}")

                    if corrected_dist < global_min_dist:
                        global_min_dist = corrected_dist

                    per_person_risk[pi] = {
                        "tid": tid,
                        "raw_dist": raw_dist,
                        "corrected_dist": corrected_dist,
                        "state": final_state,
                        "in_cone": in_cone,
                        "approaching": approaching,
                    }

            proximity_tracker.cleanup(frame_idx)

            # Clean distance history for gone persons
            for tid in list(person_dist_history):
                if tid not in seen_tids:
                    del person_dist_history[tid]

            # --- Global risk state ---
            all_states = [v["state"] for v in per_person_risk.values()]
            if "DANGER" in all_states:
                global_state = "DANGER"
            elif "WARNING" in all_states:
                global_state = "WARNING"
            else:
                global_state = "SAFE"

            # ---------------------------------------------------------------
            # Visualization — minimal & clean
            # ---------------------------------------------------------------
            viz = frame.copy()

            # Forklift bbox: always yellow
            if show_forklift_fi >= 0:
                fx1, fy1, fx2, fy2 = forklifts[show_forklift_fi][:4]
                cv2.rectangle(viz, (fx1, fy1), (fx2, fy2), (0, 220, 255), 2, cv2.LINE_AA)
                label_y = max(fy1 - 8, 16)
                cv2.putText(viz, "Forklift", (fx1, label_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)

            # Person bbox: color by risk state
            color_safe = (0, 200, 0)        # green
            color_warning = (0, 220, 255)    # yellow
            color_danger = (0, 0, 255)       # red

            for pi, pdata in enumerate(persons):
                px1, py1, px2, py2, _, tid = pdata
                if tid in operator_ids:
                    continue
                if tid not in stable_tids:
                    continue

                risk = per_person_risk.get(pi)
                if risk is None:
                    bbox_color = color_safe
                    person_state = "SAFE"
                else:
                    person_state = risk["state"]
                    if person_state == "DANGER":
                        bbox_color = color_danger
                    elif person_state == "WARNING":
                        bbox_color = color_warning
                    else:
                        bbox_color = color_safe

                thickness = 3 if person_state == "DANGER" else 2
                cv2.rectangle(viz, (px1, py1), (px2, py2), bbox_color, thickness, cv2.LINE_AA)

                # Distance line to forklift (only for WARNING/DANGER)
                if risk is not None and person_state != "SAFE" and show_forklift_fi >= 0:
                    fbox = forklifts[show_forklift_fi]
                    f_foot = tuple(map(int, _bottom_center(fbox)))
                    p_foot = tuple(map(int, _bottom_center(pdata)))

                    if person_state == "DANGER":
                        line_color = (0, 0, 255)
                        line_thick = 3
                    else:
                        line_color = (0, 180, 255)
                        line_thick = 1

                    cv2.line(viz, f_foot, p_foot, line_color, line_thick, cv2.LINE_AA)

                    mid_x = (f_foot[0] + p_foot[0]) // 2
                    mid_y = (f_foot[1] + p_foot[1]) // 2 - 10
                    dist_txt = f"{risk['raw_dist']:.0f}px"
                    cv2.putText(viz, dist_txt, (mid_x, mid_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.putText(viz, dist_txt, (mid_x, mid_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, line_color, 1, cv2.LINE_AA)

            non_operator_persons = sum(1 for p in persons if p[5] not in operator_ids and p[5] in stable_tids)
            viz = _draw_status_card(viz, status=global_state, min_dist=global_min_dist,
                                    forklift_count=1 if show_forklift_fi >= 0 else 0,
                                    person_count=non_operator_persons,
                                    fl_moving=fl_moving)

            writer.write(viz)
            frame_idx += 1

    finally:
        cap.release()
        writer.release()

    elapsed = time.time() - t_start
    _reencode_h264(out_path, fps)
    print(f"\n[DONE] {out_path}  ({frame_idx} frames, {elapsed:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
