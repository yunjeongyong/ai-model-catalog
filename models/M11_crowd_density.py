#!/usr/bin/env python3
"""
Head density visualization inside a polygon.

Counts heads inside the polygon per frame, computes density (count / area_m2),
assigns a congestion status, and overlays the results on the video.

Uses head detections from rfdetr_track_videos.py (det-only .dets.csv) or tracks.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


@dataclass
class TrackRow:
    frame_idx: int
    time_sec: float
    track_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    score: float


@dataclass
class DetRow:
    frame_idx: int
    time_sec: float
    det_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    score: float


def _load_gif_frames(gif_path: Path, target_h: int = 80) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Load all frames from a GIF as (bgr, alpha) pairs with transparency preserved."""
    frames: List[Tuple[np.ndarray, np.ndarray]] = []
    if not gif_path.exists():
        return frames
    try:
        from PIL import Image

        gif = Image.open(str(gif_path))
        for i in range(getattr(gif, "n_frames", 1)):
            gif.seek(i)
            rgba = gif.convert("RGBA")
            orig_w, orig_h = rgba.size
            scale = float(target_h) / float(orig_h)
            new_w = int(orig_w * scale)
            rgba = rgba.resize((new_w, target_h), Image.LANCZOS)
            arr = np.array(rgba)
            bgr = cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR)
            alpha = arr[:, :, 3].astype(np.float32) / 255.0
            frames.append((bgr, alpha))
    except Exception:
        pass
    return frames


def _overlay_gif_frame(
    bgr: np.ndarray, gif_frame: Tuple[np.ndarray, np.ndarray], margin: int = 20
) -> None:
    """Alpha-blend a GIF frame onto the bottom-left corner of bgr (in-place)."""
    gif_bgr, alpha = gif_frame
    vh, vw = bgr.shape[:2]
    gh, gw = gif_bgr.shape[:2]
    y0 = vh - gh - margin
    x0 = margin
    if y0 < 0 or x0 < 0:
        return
    roi = bgr[y0 : y0 + gh, x0 : x0 + gw]
    alpha3 = np.stack([alpha, alpha, alpha], axis=2)
    blended = (gif_bgr.astype(np.float32) * alpha3 + roi.astype(np.float32) * (1.0 - alpha3))
    roi[:] = blended.astype(np.uint8)


def _load_polygon_points(polygon_json: Path) -> np.ndarray:
    if not polygon_json.exists():
        raise FileNotFoundError(f"Polygon JSON not found: {polygon_json}")
    data = json.loads(polygon_json.read_text(encoding="utf-8"))
    points = None
    polys = data.get("polygons")
    if isinstance(polys, list) and polys and isinstance(polys[0], dict):
        points = polys[0].get("points")
    if points is None:
        points = data.get("points_used")
    if not isinstance(points, list) or len(points) < 3:
        raise ValueError("Polygon needs >=3 points in JSON (polygons[0].points or points_used).")
    return np.array(points, dtype=np.int32).reshape((-1, 1, 2))


def _center_xyxy(x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float]:
    return (0.5 * (x1 + x2), 0.5 * (y1 + y2))


def _bottom_center_xyxy(x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float]:
    return (0.5 * (x1 + x2), float(y2))


def _read_tracks_csv(tracks_csv: Path) -> List[TrackRow]:
    rows: List[TrackRow] = []
    with tracks_csv.open("r", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for r in rd:
            try:
                rows.append(
                    TrackRow(
                        frame_idx=int(float(r["frame_idx"])),
                        time_sec=float(r["time_sec"]),
                        track_id=int(float(r["track_id"])),
                        x1=float(r["x1"]),
                        y1=float(r["y1"]),
                        x2=float(r["x2"]),
                        y2=float(r["y2"]),
                        score=float(r["score"]),
                    )
                )
            except Exception:
                continue
    return rows


def _read_dets_csv(dets_csv: Path) -> List[DetRow]:
    rows: List[DetRow] = []
    with dets_csv.open("r", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for r in rd:
            try:
                rows.append(
                    DetRow(
                        frame_idx=int(float(r["frame_idx"])),
                        time_sec=float(r["time_sec"]),
                        det_id=int(float(r["det_id"])),
                        x1=float(r["x1"]),
                        y1=float(r["y1"]),
                        x2=float(r["x2"]),
                        y2=float(r["y2"]),
                        score=float(r["score"]),
                    )
                )
            except Exception:
                continue
    return rows


def _iou_xyxy(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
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
    aa = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ba = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    denom = aa + ba - inter
    return float(inter / denom) if denom > 0.0 else 0.0


class DetOnlyAssociator:
    def __init__(self, *, iou_thr: float, max_age: int) -> None:
        self.iou_thr = float(iou_thr)
        self.max_age = int(max_age)
        self.active: Dict[int, Dict[str, float]] = {}
        self.next_id = 1

    def update(
        self,
        *,
        frame_idx: int,
        dets: List[DetRow],
        contour: np.ndarray,
        point_mode: str,
    ) -> List[Tuple[int, float, float, float, float, bool, float, float]]:
        stale = [pid for pid, info in self.active.items() if frame_idx - int(info["last_frame"]) > self.max_age]
        for pid in stale:
            self.active.pop(pid, None)

        active_ids = list(self.active.keys())
        pairs: List[Tuple[float, int, int]] = []
        for ai, pid in enumerate(active_ids):
            a = (
                float(self.active[pid]["x1"]),
                float(self.active[pid]["y1"]),
                float(self.active[pid]["x2"]),
                float(self.active[pid]["y2"]),
            )
            for di, d in enumerate(dets):
                b = (float(d.x1), float(d.y1), float(d.x2), float(d.y2))
                iou = _iou_xyxy(a, b)
                if iou >= self.iou_thr:
                    pairs.append((iou, ai, di))
        pairs.sort(reverse=True, key=lambda x: x[0])

        assigned_active = set()
        assigned_det = set()
        det_to_pid: Dict[int, int] = {}
        for _iou, ai, di in pairs:
            if ai in assigned_active or di in assigned_det:
                continue
            pid = active_ids[ai]
            det_to_pid[di] = pid
            assigned_active.add(ai)
            assigned_det.add(di)

        out_rows: List[Tuple[int, float, float, float, float, bool, float, float]] = []
        for di, d in enumerate(dets):
            pid = det_to_pid.get(di)
            if pid is None:
                pid = self.next_id
                self.next_id += 1

            if point_mode == "bottom_center":
                px, py = _bottom_center_xyxy(d.x1, d.y1, d.x2, d.y2)
            else:
                px, py = _center_xyxy(d.x1, d.y1, d.x2, d.y2)
            inside = cv2.pointPolygonTest(contour, (float(px), float(py)), False) >= 0

            self.active[pid] = {
                "x1": float(d.x1),
                "y1": float(d.y1),
                "x2": float(d.x2),
                "y2": float(d.y2),
                "last_frame": float(frame_idx),
            }

            out_rows.append((pid, d.x1, d.y1, d.x2, d.y2, inside, px, py))

        return out_rows


def _draw_panel(
    img: np.ndarray,
    lines: List[str],
    *,
    x: int = 20,
    y: int = 20,
    alpha: float = 0.35,
    font_scale: float = 1.0,
    thickness: int = 2,
    pad: int = 8,
) -> None:
    if not lines:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    sizes = [cv2.getTextSize(s, font, font_scale, thickness)[0] for s in lines]
    text_h = max(1, max(h for _w, h in sizes))
    line_h = text_h + 8
    box_w = max(w for w, _h in sizes) + pad * 2
    box_h = line_h * len(lines) + pad * 2
    x1, y1 = int(x), int(y)
    x2, y2 = int(x1 + box_w), int(y1 + box_h)

    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
    a = float(np.clip(alpha, 0.0, 1.0))
    cv2.addWeighted(overlay, a, img, 1.0 - a, 0, img)

    ty = y1 + pad + text_h
    for s in lines:
        cv2.putText(img, s, (x1 + pad, ty), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
        ty += line_h


def _get_font_paths() -> dict[str, str]:
    candidates = [Path.cwd(), Path("/raid/jeonghwanlee"), Path("/raid/jeonghwanlee/detection_task/test_videos/test_files")]
    for d in candidates:
        a = d / "Inter-SemiBold.ttf"
        b = d / "Inter-Regular.ttf"
        c = d / "Inter-Medium.ttf"
        if a.exists() and b.exists() and c.exists():
            return {"title": str(a), "label": str(b), "value": str(c)}
    dejavu = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    return {"title": dejavu, "label": dejavu, "value": dejavu}


def _level_color(level: str) -> tuple[int, int, int, int]:
    colors = {
        "LOS A": (100, 220, 100, 255),
        "LOS B": (160, 220, 100, 255),
        "LOS C": (220, 220, 100, 255),
        "LOS D": (255, 180, 80, 255),
        "LOS E": (255, 120, 80, 255),
        "LOS F": (255, 80, 80, 255),
    }
    return colors.get(level, (160, 220, 160, 255))


def _level_color_bgr(level: str) -> tuple[int, int, int]:
    colors = {
        "LOS A": (100, 220, 100),
        "LOS B": (100, 220, 160),
        "LOS C": (100, 220, 220),
        "LOS D": (80, 180, 255),
        "LOS E": (80, 120, 255),
        "LOS F": (80, 80, 255),
    }
    return colors.get(level, (160, 220, 160))


def _draw_density_card(
    bgr: np.ndarray,
    *,
    head_count: int,
    area_m2: float,
    density: float,
    level: str,
) -> np.ndarray:
    try:
        from PIL import Image, ImageDraw, ImageFont  # pillow required

        h, w = bgr.shape[:2]
        base = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        fp = _get_font_paths()
        try:
            font_title = ImageFont.truetype(fp["title"], 34)
            font_label = ImageFont.truetype(fp["label"], 28)
            font_value = ImageFont.truetype(fp["value"], 34)
        except Exception:
            font_title = ImageFont.load_default()
            font_label = ImageFont.load_default()
            font_value = ImageFont.load_default()

        card_w = 620
        card_x = 30
        card_y = 30
        pad_x = 26
        pad_y = 20
        row_gap = 14
        bg_color = (25, 35, 40, 170)
        radius = 16

        def _text_size(txt: str, fnt) -> tuple[int, int]:
            try:
                b = draw.textbbox((0, 0), txt, font=fnt)
                return int(b[2] - b[0]), int(b[3] - b[1])
            except Exception:
                return (len(txt) * 10, 20)

        title = "Crowd Density Assessment"
        title_w, title_h = _text_size(title, font_title)

        r1_w, r1_h = _text_size("Head Count:", font_label)
        v1_txt = str(head_count)
        v1_w, v1_h = _text_size(v1_txt, font_value)

        r2_w, r2_h = _text_size("Area:", font_label)
        v2_txt = f"{area_m2:.1f} m\u00b2"
        v2_w, v2_h = _text_size(v2_txt, font_value)

        r3_w, r3_h = _text_size("Density:", font_label)
        v3_txt = f"{density:.2f} / m\u00b2"
        v3_w, v3_h = _text_size(v3_txt, font_value)

        r4_w, r4_h = _text_size("Level:", font_label)
        v4_txt = str(level)
        v4_w, v4_h = _text_size(v4_txt, font_value)

        divider_gap_top = 12
        divider_gap_bottom = 16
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
            + row_gap
            + max(r4_h, v4_h)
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
        draw.text((x0 + pad_x, r1_y0), "Head Count:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v1_w, r1_y0 - 4), v1_txt, font=font_value, fill=(255, 255, 255, 255))

        r2_y0 = r1_y0 + max(r1_h, v1_h) + row_gap
        draw.text((x0 + pad_x, r2_y0), "Area:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v2_w, r2_y0 - 4), v2_txt, font=font_value, fill=(200, 200, 200, 255))

        r3_y0 = r2_y0 + max(r2_h, v2_h) + row_gap
        draw.text((x0 + pad_x, r3_y0), "Density:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v3_w, r3_y0 - 4), v3_txt, font=font_value, fill=(255, 255, 255, 255))

        r4_y0 = r3_y0 + max(r3_h, v3_h) + row_gap
        draw.text((x0 + pad_x, r4_y0), "Level:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v4_w, r4_y0 - 4), v4_txt, font=font_value, fill=_level_color(level))

        out = Image.alpha_composite(base, overlay).convert("RGB")
        return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
    except Exception:
        out = bgr.copy()
        cv2.rectangle(out, (20, 20), (520, 210), (25, 35, 40), -1)
        cv2.putText(out, "Crowd Density Assessment", (40, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 230, 230), 2)
        cv2.putText(out, f"Head Count: {head_count}", (40, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(out, f"Area: {area_m2:.1f} m2", (40, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
        cv2.putText(out, f"Density: {density:.2f} / m2", (40, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(out, f"Level: {level}", (40, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, _level_color_bgr(level), 2)
        return out


def _read_json_if_exists(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _estimate_checkpoint_state(ckpt_path: Path) -> dict:
    info = {
        "ckpt_path": str(ckpt_path),
        "state_numel": 0,
        "state_bytes": 0,
        "param_numel_est": 0,
        "param_bytes_est": 0,
        "buffer_numel_est": 0,
        "buffer_bytes_est": 0,
        "buffer_source": "model.buffers()",
        "ckpt_resolution": 0,
        "status": "ok",
    }
    try:
        import torch  # type: ignore
        from rfdetr import RFDETRLarge  # type: ignore

        state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
            sd = state["model"]
        elif isinstance(state, dict):
            sd = state
        else:
            info["status"] = f"unexpected checkpoint format: {type(state)}"
            return info

        state_numel = 0
        state_bytes = 0
        for v in sd.values():
            if not hasattr(v, "numel"):
                continue
            numel = int(v.numel())
            itemsize = int(getattr(v, "element_size", lambda: 4)())
            state_numel += numel
            state_bytes += int(numel * itemsize)

        ckpt_args = state.get("args") if isinstance(state, dict) else None
        ckpt_resolution = int(getattr(ckpt_args, "resolution", 896) or 896)
        ckpt_num_classes = None
        for k in ("class_embed.weight", "class_embed.bias"):
            if k in sd:
                ckpt_num_classes = int(sd[k].shape[0])
                break
        if ckpt_num_classes is None:
            ckpt_num_classes = int(getattr(ckpt_args, "num_classes", 2) or 2)

        model = RFDETRLarge(device="cpu", pretrain_weights=None, num_classes=ckpt_num_classes, resolution=ckpt_resolution)
        try:
            cur_c = int(model.model.model.class_embed.weight.shape[0])
            if cur_c != int(ckpt_num_classes):
                model.model.model.reinitialize_detection_head(int(ckpt_num_classes))
        except Exception:
            pass
        model.model.model.load_state_dict(sd, strict=False)

        param_numel = 0
        param_bytes = 0
        for p in model.model.model.parameters():
            numel = int(p.numel())
            param_numel += numel
            param_bytes += int(numel * int(p.element_size()))

        buffer_numel = 0
        buffer_bytes = 0
        for b in model.model.model.buffers():
            numel = int(b.numel())
            buffer_numel += numel
            buffer_bytes += int(numel * int(b.element_size()))

        info["state_numel"] = int(state_numel)
        info["state_bytes"] = int(state_bytes)
        info["buffer_numel_est"] = int(buffer_numel)
        info["buffer_bytes_est"] = int(buffer_bytes)
        info["param_numel_est"] = int(param_numel)
        info["param_bytes_est"] = int(param_bytes)
        info["ckpt_resolution"] = int(ckpt_resolution)
    except Exception as e:
        info["status"] = f"failed to read ckpt: {e}"
    return info


def _estimate_frame_buffers(*, w: int, h: int, buffers: int = 2) -> dict:
    frame_bytes = int(w * h * 3)
    return {
        "frame_shape": f"{w}x{h}x3",
        "frame_bytes": frame_bytes,
        "frame_buffer_count_est": int(buffers),
        "frame_buffer_bytes_est": int(frame_bytes * int(buffers)),
    }


def _level_from_density(density: float) -> str:
    if density < 0.3:
        return "LOS A"
    if density < 0.5:
        return "LOS B"
    if density < 0.7:
        return "LOS C"
    if density < 1.1:
        return "LOS D"
    if density < 2.2:
        return "LOS E"
    return "LOS F"


def _run_det_only(
    *,
    python_path: str,
    tracker_script: Path,
    video_path: Path,
    ckpt_path: Path,
    out_dir: Path,
    det_threshold: float,
    display_threshold: float,
) -> None:
    cmd = [
        str(python_path),
        str(tracker_script),
        "--video",
        str(video_path),
        "--ckpt",
        str(ckpt_path),
        "--out-dir",
        str(out_dir),
        "--det-only",
        "1",
        "--det-threshold",
        str(det_threshold),
        "--display-threshold",
        str(display_threshold),
    ]
    print("[run] " + " ".join(cmd), flush=True)
    p = subprocess.run(cmd, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"Detection failed with exit code {p.returncode}")


def _run_tracking(
    *,
    python_path: str,
    tracker_script: Path,
    video_path: Path,
    ckpt_path: Path,
    out_dir: Path,
    det_threshold: float,
    display_threshold: float,
) -> None:
    cmd = [
        str(python_path),
        str(tracker_script),
        "--video",
        str(video_path),
        "--ckpt",
        str(ckpt_path),
        "--out-dir",
        str(out_dir),
        "--det-threshold",
        str(det_threshold),
        "--display-threshold",
        str(display_threshold),
    ]
    print("[run] " + " ".join(cmd), flush=True)
    p = subprocess.run(cmd, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"Tracking failed with exit code {p.returncode}")


def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Head density inside a polygon (per-frame occupancy)")
    ap.add_argument("--video", default=str(here / "E05_035.mp4"))
    ap.add_argument("--polygon-json", default=str(here / "points_20260123_092816.json"))
    ap.add_argument("--area-m2", type=float, default=100.8)
    ap.add_argument(
        "--ckpt",
        default="/raid/jeonghwanlee/detection_task/outputs/rfdetr_stage5_10_last_infer/checkpoint_best_total.pth",
    )
    ap.add_argument("--out-dir", default=str(here))
    ap.add_argument("--det-threshold", type=float, default=0.60)
    ap.add_argument("--display-threshold", type=float, default=0.60)
    ap.add_argument("--point", choices=["center", "bottom_center"], default="center")
    ap.add_argument("--mode", choices=["auto", "det", "track"], default="track")
    ap.add_argument("--dets-csv", default="", help="Optional: use existing dets.csv")
    ap.add_argument("--tracks-csv", default="", help="Optional: use existing tracks.csv")
    ap.add_argument("--det-only-iou", type=float, default=0.30, help="Det-only pseudo-ID IoU threshold")
    ap.add_argument("--det-only-max-age", type=int, default=8, help="Det-only pseudo-ID max age (frames)")
    ap.add_argument("--display-grace", type=int, default=5, help="Keep showing bbox for N extra frames after last detection (reduces flickering)")
    ap.add_argument("--panel-alpha", type=float, default=0.35)
    ap.add_argument("--font-scale", type=float, default=1.0)
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()
    t_total_start = time.perf_counter()

    video_path = Path(str(args.video))
    polygon_json = Path(str(args.polygon_json))
    ckpt_path = Path(str(args.ckpt))
    out_dir = Path(str(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not polygon_json.exists():
        raise FileNotFoundError(f"Polygon JSON not found: {polygon_json}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    tracker_script = Path("/raid/jeonghwanlee/detection_task/src/rfdetr_track_videos.py")
    if not tracker_script.exists():
        raise FileNotFoundError(f"Missing tracker script: {tracker_script}")

    stem = video_path.stem
    dets_csv = Path(str(args.dets_csv)) if str(args.dets_csv).strip() else out_dir / f"{stem}.dets.csv"
    tracks_csv = Path(str(args.tracks_csv)) if str(args.tracks_csv).strip() else out_dir / f"{stem}.tracks.csv"

    mode = str(args.mode).strip().lower()
    if mode == "auto":
        if tracks_csv.exists():
            mode = "track"
        elif dets_csv.exists():
            mode = "det"
        else:
            mode = "track"

    if mode == "track" and not tracks_csv.exists():
        _run_tracking(
            python_path=str(args.python),
            tracker_script=tracker_script,
            video_path=video_path,
            ckpt_path=ckpt_path,
            out_dir=out_dir,
            det_threshold=float(args.det_threshold),
            display_threshold=float(args.display_threshold),
        )

    if mode == "det" and not dets_csv.exists():
        _run_det_only(
            python_path=str(args.python),
            tracker_script=tracker_script,
            video_path=video_path,
            ckpt_path=ckpt_path,
            out_dir=out_dir,
            det_threshold=float(args.det_threshold),
            display_threshold=float(args.display_threshold),
        )

    if mode == "det" and not dets_csv.exists():
        raise FileNotFoundError(f"dets.csv not found: {dets_csv}")
    if mode == "track" and not tracks_csv.exists():
        raise FileNotFoundError(f"tracks.csv not found: {tracks_csv}")

    contour = _load_polygon_points(polygon_json)
    area_m2 = float(args.area_m2)
    if area_m2 <= 0.0:
        raise ValueError("--area-m2 must be > 0")

    per_frame_det: Dict[int, List[DetRow]] = {}
    per_frame_tr: Dict[int, List[TrackRow]] = {}
    if mode == "det":
        rows_det = _read_dets_csv(dets_csv)
        if not rows_det:
            raise RuntimeError("dets.csv is empty or unreadable.")
        for r in rows_det:
            per_frame_det.setdefault(int(r.frame_idx), []).append(r)
    else:
        rows_tr = _read_tracks_csv(tracks_csv)
        if not rows_tr:
            raise RuntimeError("tracks.csv is empty or unreadable.")
        for r in rows_tr:
            per_frame_tr.setdefault(int(r.frame_idx), []).append(r)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_video = out_dir / f"{stem}.head_density.mp4"
    out_csv = out_dir / f"{stem}.head_density.csv"
    out_json = out_dir / f"{stem}.head_density_summary.json"
    out_run_info = out_dir / f"{stem}.head_density_run_info.json"

    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open VideoWriter: {out_video}")

    gif_path = Path(__file__).resolve().parent / "Green Security Camera.gif"
    gif_frames = _load_gif_frames(gif_path, target_h=80)
    gif_total = len(gif_frames)

    max_count = 0
    sum_count = 0
    frame_idx = -1
    display_grace = int(args.display_grace)
    # {pid: (x1, y1, x2, y2, px, py, last_seen_frame)} for temporal smoothing
    active_display: Dict[int, Tuple[float, float, float, float, float, float, int]] = {}
    assoc = None
    if mode == "det":
        assoc = DetOnlyAssociator(iou_thr=float(args.det_only_iou), max_age=int(args.det_only_max_age))
    try:
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["frame_idx", "time_sec", "count", "density", "level"])

            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_idx += 1
                t = frame_idx / fps if fps > 0 else 0.0

                current_count = 0
                if mode == "det":
                    assert assoc is not None
                    dets = per_frame_det.get(frame_idx, [])
                    rows_out = assoc.update(
                        frame_idx=frame_idx,
                        dets=dets,
                        contour=contour,
                        point_mode=str(args.point),
                    )
                    for _pid, x1, y1, x2, y2, inside, px, py in rows_out:
                        if not inside:
                            continue
                        current_count += 1
                        active_display[_pid] = frame_idx
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 0), 2)
                        cv2.circle(frame, (int(px), int(py)), 4, (255, 255, 0), -1)
                else:
                    rows = per_frame_tr.get(frame_idx, [])
                    for r in rows:
                        x1, y1, x2, y2 = r.x1, r.y1, r.x2, r.y2
                        if args.point == "bottom_center":
                            px, py = _bottom_center_xyxy(x1, y1, x2, y2)
                        else:
                            px, py = _center_xyxy(x1, y1, x2, y2)
                        inside = cv2.pointPolygonTest(contour, (float(px), float(py)), False) >= 0
                        if not inside:
                            continue
                        current_count += 1
                        active_display[r.track_id] = frame_idx
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 255, 0), 2)
                        cv2.circle(frame, (int(px), int(py)), 4, (255, 255, 0), -1)

                # Stabilize count: include recently-seen IDs within grace window
                expired = []
                grace_count = 0
                for pid, last_f in active_display.items():
                    age = frame_idx - last_f
                    if age > display_grace:
                        expired.append(pid)
                    elif age > 0:
                        grace_count += 1
                for pid in expired:
                    active_display.pop(pid, None)
                count_inside = current_count + grace_count

                density = float(count_inside) / area_m2
                level = _level_from_density(density)

                max_count = max(max_count, count_inside)
                sum_count += count_inside

                wr.writerow([frame_idx, f"{t:.3f}", count_inside, f"{density:.3f}", level])

                overlay = frame.copy()
                cv2.fillPoly(overlay, [contour], (0, 0, 255))
                cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
                cv2.polylines(frame, [contour], True, (0, 0, 255), 2)

                frame = _draw_density_card(
                    frame,
                    head_count=count_inside,
                    area_m2=area_m2,
                    density=density,
                    level=level,
                )

                if gif_total > 0:
                    _overlay_gif_frame(frame, gif_frames[frame_idx % gif_total])

                writer.write(frame)
    finally:
        cap.release()
        writer.release()

    n_frames = max(1, frame_idx + 1)
    summary = {
        "video": str(video_path),
        "polygon_json": str(polygon_json),
        "area_m2": area_m2,
        "mode": mode,
        "dets_csv": str(dets_csv) if mode == "det" else "",
        "tracks_csv": str(tracks_csv) if mode == "track" else "",
        "max_count": int(max_count),
        "avg_count": float(sum_count) / float(n_frames),
    }
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    rfdetr_suffix = "det" if mode == "det" else "track"
    rfdetr_summary_path = out_dir / f"{stem}.{rfdetr_suffix}.summary.json"
    rfdetr_summary = _read_json_if_exists(rfdetr_summary_path)
    rfdetr_vram = rfdetr_summary.get("vram") if isinstance(rfdetr_summary, dict) else None
    processing_fps = float(rfdetr_summary.get("processing_fps", 0.0)) if isinstance(rfdetr_summary, dict) else 0.0
    total_seconds = float(time.perf_counter() - t_total_start)
    total_process_fps = float(n_frames) / total_seconds if total_seconds > 0 else 0.0
    vram_min = None
    vram_max = None
    if isinstance(rfdetr_vram, dict):
        if rfdetr_vram.get("max_allocated_bytes") is not None:
            vram_min = int(rfdetr_vram["max_allocated_bytes"])
        if rfdetr_vram.get("max_reserved_bytes") is not None:
            vram_max = int(rfdetr_vram["max_reserved_bytes"])

    run_info = {
        "video": str(video_path),
        "ckpt": str(ckpt_path),
        "mode": mode,
        "polygon_json": str(polygon_json),
        "render_frames": int(n_frames),
        "total_process_seconds": float(total_seconds),
        "total_process_fps": float(total_process_fps),
        "inference_fps": float(processing_fps),
        "min_required_fps_realtime_inference": float(processing_fps),
        "optimal_fps_recommended_inference": float(processing_fps) * 1.25,
        "min_required_fps_realtime_total": float(total_process_fps),
        "optimal_fps_recommended_total": float(total_process_fps) * 1.25,
        "rfdetr_summary_path": str(rfdetr_summary_path) if rfdetr_summary is not None else "",
        "rfdetr_vram": rfdetr_vram,
        "vram_required_min_bytes": vram_min,
        "vram_required_max_bytes": vram_max,
        "checkpoint_state_est": _estimate_checkpoint_state(ckpt_path),
        "frame_buffer_est": _estimate_frame_buffers(w=w, h=h),
    }
    out_run_info.write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[done] {out_video}")
    print(f"[done] {out_csv}")
    print(f"[done] {out_json}")
    print(f"[done] {out_run_info}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



