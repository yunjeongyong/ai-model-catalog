#!/usr/bin/env python3
"""
Head-based polygon pass counter using RF-DETR head detector + tracker.

Flow:
1) Run RF-DETR head tracking (rfdetr_track_videos.py) to produce tracks.csv
2) Count unique track IDs that enter the polygon (outside -> inside)
3) (Optional) Render an annotated video with polygon, tracks, and count

All outputs are written to the same directory as this script by default.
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
from typing import Dict, Iterable, List, Tuple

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


def _draw_panel(
    img: np.ndarray,
    lines: List[str],
    *,
    x: int = 20,
    y: int = 20,
    alpha: float = 0.35,
    font_scale: float = 0.8,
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


def _draw_flow_card(
    bgr: np.ndarray,
    *,
    count_now: int,
    delta_txt: str,
    upbound_count: int = 0,
    downbound_count: int = 0,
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

        title = "Pedestrian Flow Analysis"
        title_w, title_h = _text_size(title, font_title)
        r1_w, r1_h = _text_size("Head Count:", font_label)
        v1_w, v1_h = _text_size(str(count_now), font_value)
        r2_w, r2_h = _text_size("Upbound Head Count:", font_label)
        v2_w, v2_h = _text_size(str(upbound_count), font_value)
        r3_w, r3_h = _text_size("Downbound Head Count:", font_label)
        v3_w, v3_h = _text_size(str(downbound_count), font_value)
        r4_w, r4_h = _text_size("Delta:", font_label)
        v4_w, v4_h = _text_size(str(delta_txt), font_value)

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
        draw.text((x1 - pad_x - v1_w, r1_y0 - 4), f"{int(count_now)}", font=font_value, fill=(255, 255, 255, 255))

        r2_y0 = r1_y0 + max(r1_h, v1_h) + row_gap
        draw.text((x0 + pad_x, r2_y0), "Upbound Head Count:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v2_w, r2_y0 - 4), f"{int(upbound_count)}", font=font_value, fill=(0, 255, 255, 255))

        r3_y0 = r2_y0 + max(r2_h, v2_h) + row_gap
        draw.text((x0 + pad_x, r3_y0), "Downbound Head Count:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v3_w, r3_y0 - 4), f"{int(downbound_count)}", font=font_value, fill=(255, 255, 0, 255))

        r4_y0 = r3_y0 + max(r3_h, v3_h) + row_gap
        draw.text((x0 + pad_x, r4_y0), "Delta:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v4_w, r4_y0 - 4), str(delta_txt), font=font_value, fill=(160, 220, 160, 255))

        out = Image.alpha_composite(base, overlay).convert("RGB")
        return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
    except Exception:
        out = bgr.copy()
        cv2.rectangle(out, (20, 20), (520, 210), (25, 35, 40), -1)
        cv2.putText(out, "Pedestrian Flow Analysis", (40, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 230, 230), 2)
        cv2.putText(out, f"Head Count: {int(count_now)}", (40, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(out, f"Upbound: {int(upbound_count)}", (40, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.putText(out, f"Downbound: {int(downbound_count)}", (40, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.putText(out, f"Delta: {str(delta_txt)}", (40, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (160, 220, 160), 2)
        return out


def _estimate_checkpoint_state(ckpt_path: Path) -> Dict[str, float | int | str]:
    info: Dict[str, float | int | str] = {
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


def _estimate_frame_buffers(*, w: int, h: int, buffers: int = 2) -> Dict[str, float | int | str]:
    frame_bytes = int(w * h * 3)
    return {
        "frame_shape": f"{w}x{h}x3",
        "frame_bytes": frame_bytes,
        "frame_buffer_count_est": int(buffers),
        "frame_buffer_bytes_est": int(frame_bytes * int(buffers)),
    }


def _get_video_meta(video_path: Path) -> Dict[str, float | int]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"fps": 0.0, "w": 0, "h": 0, "total_frames": 0}
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return {"fps": fps, "w": w, "h": h, "total_frames": total_frames}


def _read_json_if_exists(path: Path) -> Dict[str, object] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _bytes_to_gib(bytes_val: int | float | None) -> float | None:
    if bytes_val is None:
        return None
    return float(bytes_val) / float(1024**3)


def _bytes_to_mib(bytes_val: int | float | None) -> float | None:
    if bytes_val is None:
        return None
    return float(bytes_val) / float(1024**2)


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
    def __init__(self, *, iou_thr: float, max_age: int, min_hits: int = 3) -> None:
        self.iou_thr = float(iou_thr)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.active: Dict[int, Dict[str, float]] = {}
        self.next_id = 1
        self.counted_ids: set[int] = set()

    def update(
        self,
        *,
        frame_idx: int,
        dets: List[DetRow],
        contour: np.ndarray,
        point_mode: str,
    ) -> Tuple[List[Tuple[int, float, float, float, float, bool, float, float]], List[Dict[str, float]]]:
        # Expire old pseudo-tracks
        stale = [pid for pid, info in self.active.items() if frame_idx - int(info["last_frame"]) > self.max_age]
        for pid in stale:
            self.active.pop(pid, None)

        # Build IoU candidates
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
        events: List[Dict[str, float]] = []

        for di, d in enumerate(dets):
            pid = det_to_pid.get(di)
            if pid is None:
                pid = self.next_id
                self.next_id += 1
                was_inside = False
                prev_hits = 0
            else:
                was_inside = bool(self.active.get(pid, {}).get("inside", 0.0) >= 0.5)
                prev_hits = int(self.active.get(pid, {}).get("hits", 0.0))

            if point_mode == "bottom_center":
                px, py = _bottom_center_xyxy(d.x1, d.y1, d.x2, d.y2)
            else:
                px, py = _center_xyxy(d.x1, d.y1, d.x2, d.y2)
            inside = cv2.pointPolygonTest(contour, (float(px), float(py)), False) >= 0

            hits = prev_hits + 1
            if inside and (not was_inside) and (pid not in self.counted_ids) and (hits >= self.min_hits):
                self.counted_ids.add(pid)
                events.append(
                    {
                        "frame_idx": float(d.frame_idx),
                        "time_sec": float(d.time_sec),
                        "track_id": float(pid),
                        "px": float(px),
                        "py": float(py),
                    }
                )

            self.active[pid] = {
                "x1": float(d.x1),
                "y1": float(d.y1),
                "x2": float(d.x2),
                "y2": float(d.y2),
                "last_frame": float(frame_idx),
                "inside": 1.0 if inside else 0.0,
                "hits": float(hits),
            }

            out_rows.append((pid, d.x1, d.y1, d.x2, d.y2, inside, px, py))

        return out_rows, events


def _count_entries(
    rows: Iterable[TrackRow],
    contour: np.ndarray,
    *,
    point_mode: str,
) -> Tuple[int, List[Dict[str, float]]]:
    counted_ids: set[int] = set()
    prev_inside: Dict[int, bool] = {}
    events: List[Dict[str, float]] = []

    for r in rows:
        if point_mode == "bottom_center":
            px, py = _bottom_center_xyxy(r.x1, r.y1, r.x2, r.y2)
        else:
            px, py = _center_xyxy(r.x1, r.y1, r.x2, r.y2)

        inside = cv2.pointPolygonTest(contour, (float(px), float(py)), False) >= 0
        was_inside = bool(prev_inside.get(r.track_id, False))

        if inside and (not was_inside) and (r.track_id not in counted_ids):
            counted_ids.add(r.track_id)
            events.append(
                {
                    "frame_idx": float(r.frame_idx),
                    "time_sec": float(r.time_sec),
                    "track_id": float(r.track_id),
                    "px": float(px),
                    "py": float(py),
                }
            )

        prev_inside[r.track_id] = inside

    return len(counted_ids), events


def _count_entries_det_only(
    rows: List[DetRow],
    contour: np.ndarray,
    *,
    point_mode: str,
    iou_thr: float,
    max_age: int,
    min_hits: int = 3,
) -> Tuple[int, List[Dict[str, float]]]:
    rows_sorted = sorted(rows, key=lambda r: (int(r.frame_idx), int(r.det_id)))
    assoc = DetOnlyAssociator(iou_thr=float(iou_thr), max_age=int(max_age), min_hits=int(min_hits))
    events: List[Dict[str, float]] = []

    cur_frame = None
    buf: List[DetRow] = []

    def flush_frame(frame_idx: int, dets: List[DetRow]) -> None:
        if not dets:
            return
        _rows, ev = assoc.update(frame_idx=frame_idx, dets=dets, contour=contour, point_mode=point_mode)
        if ev:
            events.extend(ev)

    for r in rows_sorted:
        fi = int(r.frame_idx)
        if cur_frame is None:
            cur_frame = fi
        if fi != cur_frame:
            flush_frame(cur_frame, buf)
            buf = []
            cur_frame = fi
        buf.append(r)
    if cur_frame is not None:
        flush_frame(cur_frame, buf)

    return len(assoc.counted_ids), events


def _run_tracking(
    *,
    python_path: str,
    tracker_script: Path,
    video_path: Path,
    ckpt_path: Path,
    out_dir: Path,
    det_threshold: float,
    display_threshold: float,
    det_only: bool,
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
    if bool(det_only):
        cmd += ["--det-only", "1"]
    print("[run] " + " ".join(cmd), flush=True)
    p = subprocess.run(cmd, check=False)
    if p.returncode != 0:
        raise RuntimeError(f"Tracking failed with exit code {p.returncode}")


def _render_video(
    *,
    video_path: Path,
    out_path: Path,
    contour: np.ndarray,
    rows: List[TrackRow],
    point_mode: str,
    panel_alpha: float,
    delta_window_sec: float,
) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open VideoWriter: {out_path}")

    # Build per-frame lookup
    per_frame: Dict[int, List[TrackRow]] = {}
    for r in rows:
        per_frame.setdefault(int(r.frame_idx), []).append(r)

    poly_xy = contour.reshape((-1, 2))
    x_min = float(np.min(poly_xy[:, 0])) if len(poly_xy) else 0.0
    x_max = float(np.max(poly_xy[:, 0])) if len(poly_xy) else 0.0
    mid_x = 0.5 * (x_min + x_max)

    counted_ids: set[int] = set()
    upbound_ids: set[int] = set()
    downbound_ids: set[int] = set()
    prev_inside: Dict[int, bool] = {}
    frame_idx = -1
    counts_history: List[int] = []
    delta_window_frames = max(1, int(round(float(delta_window_sec) * float(fps))))

    processed_frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            processed_frames += 1

            # Polygon overlay
            overlay = frame.copy()
            cv2.fillPoly(overlay, [contour], (0, 0, 255))
            cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
            cv2.polylines(frame, [contour], True, (0, 0, 255), 2)

            # Tracks for this frame
            for r in per_frame.get(frame_idx, []):
                if point_mode == "bottom_center":
                    px, py = _bottom_center_xyxy(r.x1, r.y1, r.x2, r.y2)
                else:
                    px, py = _center_xyxy(r.x1, r.y1, r.x2, r.y2)

                inside = cv2.pointPolygonTest(contour, (float(px), float(py)), False) >= 0
                was_inside = bool(prev_inside.get(r.track_id, False))
                if inside and (not was_inside) and (r.track_id not in counted_ids):
                    counted_ids.add(r.track_id)
                    if float(px) < float(mid_x):
                        downbound_ids.add(r.track_id)
                    else:
                        upbound_ids.add(r.track_id)
                prev_inside[r.track_id] = inside

                if not inside:
                    continue
                # Left half = yellow (downbound), right half = sky blue (upbound)
                color = (0, 255, 255) if float(px) < float(mid_x) else (255, 255, 0)
                cv2.rectangle(frame, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), color, 2)
                cv2.circle(frame, (int(px), int(py)), 4, color, -1)

            count_now = int(len(counted_ids))
            counts_history.append(count_now)
            back_idx = max(0, frame_idx - delta_window_frames)
            delta = count_now - int(counts_history[back_idx])
            delta_txt = f"{delta:+d} (last {int(round(float(delta_window_sec)))}s)"
            frame = _draw_flow_card(
                frame,
                count_now=count_now,
                delta_txt=delta_txt,
                upbound_count=len(upbound_ids),
                downbound_count=len(downbound_ids),
            )

            writer.write(frame)
    finally:
        cap.release()
        writer.release()
    return int(processed_frames)


def _render_video_det_only(
    *,
    video_path: Path,
    out_path: Path,
    contour: np.ndarray,
    rows: List[DetRow],
    point_mode: str,
    iou_thr: float,
    max_age: int,
    min_hits: int = 3,
    panel_alpha: float,
    delta_window_sec: float,
) -> int:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open VideoWriter: {out_path}")

    rows_sorted = sorted(rows, key=lambda r: (int(r.frame_idx), int(r.det_id)))
    per_frame: Dict[int, List[DetRow]] = {}
    for r in rows_sorted:
        per_frame.setdefault(int(r.frame_idx), []).append(r)

    poly_xy = contour.reshape((-1, 2))
    x_min = float(np.min(poly_xy[:, 0])) if len(poly_xy) else 0.0
    x_max = float(np.max(poly_xy[:, 0])) if len(poly_xy) else 0.0
    mid_x = 0.5 * (x_min + x_max)

    assoc = DetOnlyAssociator(iou_thr=float(iou_thr), max_age=int(max_age), min_hits=int(min_hits))
    upbound_ids: set[int] = set()
    downbound_ids: set[int] = set()
    frame_idx = -1
    counts_history: List[int] = []
    delta_window_frames = max(1, int(round(float(delta_window_sec) * float(fps))))
    processed_frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            processed_frames += 1

            overlay = frame.copy()
            cv2.fillPoly(overlay, [contour], (0, 0, 255))
            cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
            cv2.polylines(frame, [contour], True, (0, 0, 255), 2)

            prev_counted = set(assoc.counted_ids)
            dets = per_frame.get(frame_idx, [])
            rows_out, _events = assoc.update(frame_idx=frame_idx, dets=dets, contour=contour, point_mode=point_mode)
            for pid, x1, y1, x2, y2, inside, px, py in rows_out:
                if pid in assoc.counted_ids and pid not in prev_counted:
                    if float(px) < float(mid_x):
                        downbound_ids.add(pid)
                    else:
                        upbound_ids.add(pid)
                if not inside:
                    continue
                # Left half = yellow (downbound), right half = sky blue (upbound)
                color = (0, 255, 255) if float(px) < float(mid_x) else (255, 255, 0)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.circle(frame, (int(px), int(py)), 4, color, -1)

            count_now = int(len(assoc.counted_ids))
            counts_history.append(count_now)
            back_idx = max(0, frame_idx - delta_window_frames)
            delta = count_now - int(counts_history[back_idx])
            delta_txt = f"{delta:+d} (last {int(round(float(delta_window_sec)))}s)"
            frame = _draw_flow_card(
                frame,
                count_now=count_now,
                delta_txt=delta_txt,
                upbound_count=len(upbound_ids),
                downbound_count=len(downbound_ids),
            )

            writer.write(frame)
    finally:
        cap.release()
        writer.release()
    return int(processed_frames)


def main() -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Head polygon pass counter (RF-DETR head tracking)")
    ap.add_argument("--video", default=str(here / "E05_035.mp4"))
    ap.add_argument("--polygon-json", default=str(here / "points_20260120_094901.json"))
    ap.add_argument(
        "--ckpt",
        default="/raid/jeonghwanlee/detection_task/outputs/rfdetr_stage5_10_last_infer/checkpoint_best_total.pth",
    )
    ap.add_argument("--out-dir", default=str(here))
    ap.add_argument("--det-threshold", type=float, default=0.35)
    ap.add_argument("--display-threshold", type=float, default=0.35)
    ap.add_argument("--point", choices=["center", "bottom_center"], default="center")
    ap.add_argument("--mode", choices=["auto", "track", "det"], default="auto", help="auto=tracks.csv if exists else dets.csv")
    ap.add_argument("--skip-track", action="store_true", help="Skip tracking step if tracks.csv already exists.")
    ap.add_argument("--tracks-csv", default="", help="Optional: use existing tracks.csv instead of running tracker.")
    ap.add_argument("--dets-csv", default="", help="Optional: use existing dets.csv (det-only output).")
    ap.add_argument("--render", type=int, default=1, help="1=render annotated video, 0=skip")
    ap.add_argument("--det-only-iou", type=float, default=0.30, help="Det-only pseudo-ID IoU threshold")
    ap.add_argument("--det-only-max-age", type=int, default=8, help="Det-only pseudo-ID max age (frames)")
    ap.add_argument("--min-hits", type=int, default=3, help="Min frames a pseudo-ID must be tracked before counting (reduces flickering false counts)")
    ap.add_argument("--panel-alpha", type=float, default=0.35, help="Panel background alpha (0~1, lower=more transparent)")
    ap.add_argument("--delta-window-sec", type=float, default=5.0, help="Delta window in seconds for panel display")
    ap.add_argument("--min-width", type=int, default=0, help="Optional: minimum video width in pixels (0=skip)")
    ap.add_argument("--min-height", type=int, default=0, help="Optional: minimum video height in pixels (0=skip)")
    ap.add_argument("--max-width", type=int, default=0, help="Optional: maximum video width in pixels (0=skip)")
    ap.add_argument("--max-height", type=int, default=0, help="Optional: maximum video height in pixels (0=skip)")
    ap.add_argument("--python", default=sys.executable, help="Python executable for running rfdetr_track_videos.py")
    args = ap.parse_args()
    t_total_start = time.perf_counter()

    video_path = Path(str(args.video))
    polygon_json = Path(str(args.polygon_json))
    ckpt_path = Path(str(args.ckpt))
    out_dir = Path(str(args.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    tracker_script = Path("/raid/jeonghwanlee/detection_task/src/rfdetr_track_videos.py")
    if not tracker_script.exists():
        raise FileNotFoundError(f"Missing tracker script: {tracker_script}")

    stem = video_path.stem
    tracks_csv = Path(str(args.tracks_csv)) if str(args.tracks_csv).strip() else out_dir / f"{stem}.tracks.csv"
    dets_csv = Path(str(args.dets_csv)) if str(args.dets_csv).strip() else out_dir / f"{stem}.dets.csv"

    mode = str(args.mode).strip().lower()
    if mode == "auto":
        if tracks_csv.exists():
            mode = "track"
        elif dets_csv.exists():
            mode = "det"
        else:
            mode = "track"

    suffix = "head_polygon_det" if mode == "det" else "head_polygon"
    out_counts_json = out_dir / f"{stem}.{suffix}_counts.json"
    out_events_csv = out_dir / f"{stem}.{suffix}_events.csv"
    out_render_mp4 = out_dir / f"{stem}.{suffix}_count.mp4"

    if mode == "track":
        if not bool(args.skip_track):
            if not tracks_csv.exists():
                _run_tracking(
                    python_path=str(args.python),
                    tracker_script=tracker_script,
                    video_path=video_path,
                    ckpt_path=ckpt_path,
                    out_dir=out_dir,
                    det_threshold=float(args.det_threshold),
                    display_threshold=float(args.display_threshold),
                    det_only=False,
                )

        if not tracks_csv.exists():
            raise FileNotFoundError(f"tracks.csv not found: {tracks_csv}")

        contour = _load_polygon_points(polygon_json)
        rows = _read_tracks_csv(tracks_csv)
        if not rows:
            raise RuntimeError("tracks.csv is empty or unreadable.")

        count, events = _count_entries(rows, contour, point_mode=str(args.point))

        with out_events_csv.open("w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["frame_idx", "time_sec", "track_id", "px", "py"])
            for e in events:
                wr.writerow([int(e["frame_idx"]), f"{e['time_sec']:.3f}", int(e["track_id"]), f"{e['px']:.2f}", f"{e['py']:.2f}"])

        counts_payload = {
            "video": str(video_path),
            "polygon_json": str(polygon_json),
            "tracks_csv": str(tracks_csv),
            "count": int(count),
            "rule": "outside->inside (unique track_id)",
            "point": str(args.point),
            "mode": "track",
            "det_threshold": float(args.det_threshold),
            "display_threshold": float(args.display_threshold),
        }
        out_counts_json.write_text(json.dumps(counts_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        render_frames = 0
        render_secs = 0.0
        if int(args.render) == 1:
            t0 = time.perf_counter()
            render_frames = _render_video(
                video_path=video_path,
                out_path=out_render_mp4,
                contour=contour,
                rows=rows,
                point_mode=str(args.point),
                panel_alpha=float(args.panel_alpha),
                delta_window_sec=float(args.delta_window_sec),
            )
            render_secs = float(time.perf_counter() - t0)
    else:
        if not bool(args.skip_track):
            if not dets_csv.exists():
                _run_tracking(
                    python_path=str(args.python),
                    tracker_script=tracker_script,
                    video_path=video_path,
                    ckpt_path=ckpt_path,
                    out_dir=out_dir,
                    det_threshold=float(args.det_threshold),
                    display_threshold=float(args.display_threshold),
                    det_only=True,
                )

        if not dets_csv.exists():
            raise FileNotFoundError(f"dets.csv not found: {dets_csv}")

        contour = _load_polygon_points(polygon_json)
        det_rows = _read_dets_csv(dets_csv)
        if not det_rows:
            raise RuntimeError("dets.csv is empty or unreadable.")

        count, events = _count_entries_det_only(
            det_rows,
            contour,
            point_mode=str(args.point),
            iou_thr=float(args.det_only_iou),
            max_age=int(args.det_only_max_age),
            min_hits=int(args.min_hits),
        )

        with out_events_csv.open("w", encoding="utf-8", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["frame_idx", "time_sec", "track_id", "px", "py"])
            for e in events:
                wr.writerow([int(e["frame_idx"]), f"{e['time_sec']:.3f}", int(e["track_id"]), f"{e['px']:.2f}", f"{e['py']:.2f}"])

        counts_payload = {
            "video": str(video_path),
            "polygon_json": str(polygon_json),
            "dets_csv": str(dets_csv),
            "count": int(count),
            "rule": "outside->inside (det-only pseudo-id)",
            "point": str(args.point),
            "mode": "det",
            "det_only_iou": float(args.det_only_iou),
            "det_only_max_age": int(args.det_only_max_age),
            "det_threshold": float(args.det_threshold),
            "display_threshold": float(args.display_threshold),
        }
        out_counts_json.write_text(json.dumps(counts_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        render_frames = 0
        render_secs = 0.0
        if int(args.render) == 1:
            t0 = time.perf_counter()
            render_frames = _render_video_det_only(
                video_path=video_path,
                out_path=out_render_mp4,
                contour=contour,
                rows=det_rows,
                point_mode=str(args.point),
                iou_thr=float(args.det_only_iou),
                max_age=int(args.det_only_max_age),
                min_hits=int(args.min_hits),
                panel_alpha=float(args.panel_alpha),
                delta_window_sec=float(args.delta_window_sec),
            )
            render_secs = float(time.perf_counter() - t0)

    meta = _get_video_meta(video_path)
    achieved_fps = float(render_frames) / float(render_secs) if render_secs > 0 else 0.0
    frame_buf = _estimate_frame_buffers(w=int(meta["w"]), h=int(meta["h"]))
    rfdetr_suffix = "det" if mode == "det" else "track"
    rfdetr_summary_path = out_dir / f"{stem}.{rfdetr_suffix}.summary.json"
    rfdetr_summary = _read_json_if_exists(rfdetr_summary_path)
    rfdetr_vram = rfdetr_summary.get("vram") if isinstance(rfdetr_summary, dict) else None

    processing_fps = (
        float(rfdetr_summary.get("processing_fps", 0.0))
        if isinstance(rfdetr_summary, dict)
        else float(achieved_fps)
    )
    min_width = int(args.min_width)
    min_height = int(args.min_height)
    max_width = int(args.max_width)
    max_height = int(args.max_height)
    res_ok = True
    if min_width > 0 and int(meta["w"]) < min_width:
        res_ok = False
    if min_height > 0 and int(meta["h"]) < min_height:
        res_ok = False
    if max_width > 0 and int(meta["w"]) > max_width:
        res_ok = False
    if max_height > 0 and int(meta["h"]) > max_height:
        res_ok = False

    vram_min = None
    vram_max = None
    if isinstance(rfdetr_vram, dict):
        if rfdetr_vram.get("max_allocated_bytes") is not None:
            vram_min = int(rfdetr_vram["max_allocated_bytes"])
        if rfdetr_vram.get("max_reserved_bytes") is not None:
            vram_max = int(rfdetr_vram["max_reserved_bytes"])

    total_seconds = float(time.perf_counter() - t_total_start)
    frames_for_total = 0
    if render_frames > 0:
        frames_for_total = int(render_frames)
    elif isinstance(rfdetr_summary, dict):
        try:
            frames_for_total = int(rfdetr_summary.get("frames_processed", 0) or 0)
        except Exception:
            frames_for_total = 0
    total_process_fps = float(frames_for_total) / total_seconds if total_seconds > 0 else 0.0

    run_info = {
        "video": str(video_path),
        "ckpt": str(ckpt_path),
        "mode": mode,
        "polygon_json": str(polygon_json),
        "render": int(args.render),
        "render_frames": int(render_frames),
        "render_seconds": float(render_secs),
        "achieved_fps": float(achieved_fps),
        "video_fps": float(meta["fps"]),
        "inference_fps": float(processing_fps),
        "total_process_seconds": float(total_seconds),
        "total_process_fps": float(total_process_fps),
        "min_required_fps_realtime_inference": float(processing_fps),
        "optimal_fps_recommended_inference": float(processing_fps) * 1.25,
        "min_required_fps_realtime_total": float(total_process_fps),
        "optimal_fps_recommended_total": float(total_process_fps) * 1.25,
        "fps_note": "min/optimal based on inference vs total process fps; optimal is heuristic (1.25x)",
        "resolution_constraints": {
            "min_width": int(min_width),
            "min_height": int(min_height),
            "max_width": int(max_width),
            "max_height": int(max_height),
            "video_width": int(meta["w"]),
            "video_height": int(meta["h"]),
            "passes": bool(res_ok),
        },
        "rfdetr_summary_path": str(rfdetr_summary_path) if rfdetr_summary is not None else "",
        "rfdetr_vram": rfdetr_vram,
        "vram_required_min_bytes": vram_min,
        "vram_required_max_bytes": vram_max,
        "vram_required_min_mib": _bytes_to_mib(vram_min),
        "vram_required_max_mib": _bytes_to_mib(vram_max),
        "vram_required_min_gib": _bytes_to_gib(vram_min),
        "vram_required_max_gib": _bytes_to_gib(vram_max),
        "checkpoint_state_est": _estimate_checkpoint_state(ckpt_path),
        "frame_buffer_est": frame_buf,
        "notes": [
            "Tracking/detection runs in a subprocess; GPU memory is not measured here.",
            "Param/buffer counts are computed from a CPU-loaded RF-DETR model.",
            "Frame buffer estimate is host memory, not GPU VRAM.",
        ],
    }
    out_info_json = out_dir / f"{stem}.{suffix}_run_info.json"
    out_info_json.write_text(json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[done] count={count}")
    print(f"[done] {out_counts_json}")
    print(f"[done] {out_events_csv}")
    if int(args.render) == 1:
        print(f"[done] {out_render_mp4}")
    print(f"[done] {out_info_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

