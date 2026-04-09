#!/usr/bin/env python3
"""
Fall off (사다리에서 떨어짐) 감지: 궤적 기반.

Falldown(쓰러짐)과 분리된 전용 스크립트.
- 동일 파이프라인: RF-DETR + RTMPose + track_id
- 감지 로직: track_id별 수직 위치(y) 이력 → 아래 방향 속도가 임계값 이상이면 FALL OFF

Usage:
  python run_pose_falloff_indicator_log.py --video /path/to/video.mp4
  python run_pose_falloff_indicator_log.py --velocity-threshold 250 --min-frames 5
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections import deque
from pathlib import Path
from typing import Optional, TextIO

import cv2
import numpy as np


DEFAULT_RFDETR_ENGINE = "/workspace/XIITotalEngine/engines/rfdetr_person_safety.engine"
DEFAULT_RTMPOSE_ENGINE = "/workspace/XIITotalEngine/engines/rtmpose-m.engine"

DEFAULT_VIDEO = "/workspace/video/human-accident_fall-down_rgb_0499_cctv3.mp4"
DEFAULT_SAFE_GIF = "/workspace/video/animation/Green Security Camera.gif"
DEFAULT_ALARM_GIF = "/workspace/video/animation/Sos animation.gif"


# ----- 공통 유틸 (falldown 스크립트와 동일) -----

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


def _maybe_remap_root_xaiva_to_workspace(p: str) -> str:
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


def _dedup_person_dets_by_iou(persons: list, *, iou_thr: float = 0.7) -> list:
    thr = float(iou_thr)
    if thr <= 0.0 or not persons or len(persons) <= 1:
        return list(persons)
    dets = []
    for p in persons:
        if not isinstance(p, dict):
            continue
        bb = p.get("bbox")
        if not (isinstance(bb, (list, tuple)) and len(bb) >= 4):
            continue
        x1, y1, x2, y2 = map(float, bb[:4])
        dets.append(((x1, y1, x2, y2), float(p.get("confidence", 1.0)), p))
    if len(dets) <= 1:
        return [d[2] for d in dets]
    dets.sort(key=lambda x: x[1], reverse=True)
    kept = []
    for bb, sc, p in dets:
        if any(_iou_xyxy(bb, k[0]) >= thr for k in kept):
            continue
        kept.append((bb, sc, p))
    return [k[2] for k in kept]


class _IouTrack:
    def __init__(self, tid: int, bbox_xyxy: tuple[float, float, float, float]):
        self.tid = int(tid)
        self.bbox_xyxy = bbox_xyxy
        self.age = 0


class _SimpleIouTracker:
    def __init__(self, *, iou_thr: float = 0.3, max_age: int = 30):
        self.iou_thr = float(iou_thr)
        self.max_age = int(max_age)
        self._next_id = 1
        self._tracks: dict[int, _IouTrack] = {}

    def update(self, dets_xyxy: list[tuple[float, float, float, float]]) -> list[int]:
        for tr in self._tracks.values():
            tr.age += 1
        track_ids = list(self._tracks.keys())
        unmatched_tracks = set(track_ids)
        unmatched_dets = set(range(len(dets_xyxy)))
        det_to_tid: dict[int, int] = {}
        while unmatched_tracks and unmatched_dets:
            best_iou, best_tid, best_di = -1.0, None, None
            for tid in list(unmatched_tracks):
                tr = self._tracks[tid]
                for di in list(unmatched_dets):
                    iou = _iou_xyxy(tr.bbox_xyxy, dets_xyxy[di])
                    if iou > best_iou:
                        best_iou, best_tid, best_di = iou, tid, di
            if best_tid is None or best_iou < self.iou_thr:
                break
            det_to_tid[best_di] = best_tid
            self._tracks[best_tid].bbox_xyxy = dets_xyxy[best_di]
            self._tracks[best_tid].age = 0
            unmatched_tracks.discard(best_tid)
            unmatched_dets.discard(best_di)
        for di in sorted(unmatched_dets):
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = _IouTrack(tid, dets_xyxy[di])
            det_to_tid[di] = tid
        for tid in list(self._tracks.keys()):
            if self._tracks[tid].age > self.max_age:
                del self._tracks[tid]
        return [int(det_to_tid.get(di, -1)) for di in range(len(dets_xyxy))]


class GifIndicator:
    def __init__(self, gif_path: str, fps: float = 25.0):
        from PIL import Image, ImageSequence
        self.gif_path = Path(_maybe_remap_root_xaiva_to_workspace(gif_path))
        if not self.gif_path.exists():
            raise FileNotFoundError(self.gif_path)
        self.fps = float(fps)
        frames = []
        with Image.open(self.gif_path) as im:
            for f in ImageSequence.Iterator(im):
                frames.append(cv2.cvtColor(np.array(f.convert("RGBA")), cv2.COLOR_RGBA2BGRA))
        self.frames = frames

    def render(self, t_seconds: float, size: int) -> np.ndarray:
        idx = int((t_seconds * self.fps) % len(self.frames))
        return cv2.resize(self.frames[idx], (int(size), int(size)), interpolation=cv2.INTER_AREA)


# ----- Fall off 전용: 수직 속도 기반 감지 -----

class FallOffTracker:
    """track_id별 y 이력 유지, 아래 방향 속도가 임계값 이상이면 FALL OFF."""

    def __init__(
        self,
        velocity_threshold_px_per_sec: float = 250.0,
        min_frames_above_threshold: int = 4,
        history_sec: float = 1.0,
        cooldown_sec: float = 5.0,
        fps: float = 30.0,
    ):
        self.velocity_threshold = float(velocity_threshold_px_per_sec)
        self.min_frames = max(1, int(min_frames_above_threshold))
        self.cooldown_sec = float(cooldown_sec)
        self.maxlen = max(10, int(history_sec * fps) + 1)
        self._history: dict[int, deque[tuple[float, float]]] = {}
        self._consecutive: dict[int, int] = {}
        self._last_alarm_t: dict[int, float] = {}
        self._global_last_alarm_t = -1e9

    def update(
        self,
        detections: list[tuple[int, float, float]],
        frame_t_sec: float | None = None,
    ) -> tuple[bool, list[dict]]:
        """
        detections: [(track_id, t_sec, center_y), ...]
        frame_t_sec: 현재 프레임 시간(초). detections가 비어 있을 때 cooldown 계산에 사용.
        Returns: (alarm_active, events_list)
        """
        events = []
        if not detections:
            current_t = frame_t_sec if frame_t_sec is not None else 0.0
            alarm_active = (current_t - self._global_last_alarm_t) <= self.cooldown_sec
            return alarm_active, []
        current_t = frame_t_sec if frame_t_sec is not None else detections[-1][1]
        for tid, t_sec, y_center in detections:
            if tid not in self._history:
                self._history[tid] = deque(maxlen=self.maxlen)
                self._consecutive[tid] = 0
            self._history[tid].append((t_sec, y_center))
            hist = self._history[tid]
            if len(hist) < 2:
                continue

            t_old, y_old = hist[0]
            t_new, y_new = hist[-1]
            dt = t_new - t_old
            if dt <= 1e-6:
                continue
            velocity = (y_new - y_old) / dt  # 양수 = 아래로 이동

            if velocity >= self.velocity_threshold:
                self._consecutive[tid] = self._consecutive.get(tid, 0) + 1
            else:
                self._consecutive[tid] = 0

            last_alarm = self._last_alarm_t.get(tid, -1e9)
            if self._consecutive[tid] >= self.min_frames and (t_sec - last_alarm) >= self.cooldown_sec:
                self._last_alarm_t[tid] = t_sec
                self._global_last_alarm_t = t_sec
                self._consecutive[tid] = 0
                events.append({"track_id": tid, "t_sec": t_sec, "velocity": velocity, "reason": "fall_off"})

        alarm_active = (current_t - self._global_last_alarm_t) <= self.cooldown_sec
        return alarm_active, events


def _draw_status_card(bgr: np.ndarray, *, status_txt: str, title: str = "FALL OFF STATUS") -> np.ndarray:
    status_u = str(status_txt).strip().upper()
    is_alarm = status_u != "SAFE"
    accent_rgba = (255, 80, 80, 255) if is_alarm else (160, 220, 160, 255)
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
            font_title = font_label = font_value = ImageFont.load_default()
        card_w, card_x, card_y = 600, 30, 30
        pad_x, pad_y = 28, 22
        bg_color = (25, 35, 40, 170)
        radius = 18

        def _text_size(txt: str, fnt):
            try:
                b = draw.textbbox((0, 0), txt, font=fnt)
                return int(b[2] - b[0]), int(b[3] - b[1])
            except Exception:
                return (len(txt) * 10, 20)

        _, title_h = _text_size(title, font_title)
        _, r_h = _text_size("Status:", font_label)
        v_w, v_h = _text_size(status_u, font_value)
        card_h = pad_y + title_h + 14 + 2 + 18 + max(r_h, v_h) + pad_y
        x0, y0 = card_x, card_y
        x1, y1 = card_x + card_w, card_y + card_h
        try:
            draw.rounded_rectangle((x0, y0, x1, y1), radius=radius, fill=bg_color)
        except Exception:
            draw.rectangle((x0, y0, x1, y1), fill=bg_color)
        draw.text((x0 + pad_x, y0 + pad_y), title, font=font_title, fill=(230, 230, 230, 255))
        div_y = y0 + pad_y + title_h + 14
        draw.line((x0 + 20, div_y, x1 - 20, div_y), fill=(255, 255, 255, 180), width=2)
        r_y0 = div_y + 18
        draw.text((x0 + pad_x, r_y0), "Status:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v_w, r_y0 - 4), status_u, font=font_value, fill=accent_rgba)
        out = Image.alpha_composite(base, overlay).convert("RGB")
        return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
    except Exception:
        out = bgr.copy()
        cv2.rectangle(out, (20, 20), (560, 120), (25, 35, 40), -1)
        cv2.putText(out, title, (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (230, 230, 230), 2)
        cv2.putText(out, f"Status: {status_u}", (40, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, accent_bgr, 2)
        return out


_COCO17_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6),
    (5, 6), (5, 11), (6, 12), (11, 12), (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 13), (13, 15), (12, 14), (14, 16),
]
_HEAD_KP_IDS = {0, 1, 2, 3, 4}
_UPPER_KP_IDS = {5, 6, 7, 8, 9, 10}
_LOWER_KP_IDS = {11, 12, 13, 14, 15, 16}
_COLOR_LINE, _COLOR_HEAD = (0, 255, 255), (255, 0, 0)
_COLOR_UPPER, _COLOR_LOWER = (0, 255, 0), (0, 0, 255)


def _kp_color(kp_id: int) -> tuple[int, int, int]:
    if kp_id in _HEAD_KP_IDS:
        return _COLOR_HEAD
    if kp_id in _UPPER_KP_IDS:
        return _COLOR_UPPER
    if kp_id in _LOWER_KP_IDS:
        return _COLOR_LOWER
    return _COLOR_UPPER


def _draw_pose_skeleton(bgr: np.ndarray, pose: dict, *, kp_thr: float, min_valid_kps: int = 5) -> None:
    kps = pose.get("keypoints") if isinstance(pose, dict) else None
    if not isinstance(kps, list) or len(kps) < 17:
        return
    xy = np.zeros((len(kps), 2), dtype=np.float32)
    cf = np.zeros((len(kps),), dtype=np.float32)
    for i, kp in enumerate(kps):
        if isinstance(kp, dict):
            xy[i, 0] = float(kp.get("x", 0.0))
            xy[i, 1] = float(kp.get("y", 0.0))
            cf[i] = float(kp.get("confidence", 0.0))

    def _valid(i: int) -> bool:
        return i < xy.shape[0] and cf[i] >= kp_thr and xy[i, 0] > 0 and xy[i, 1] > 0

    if sum(1 for i in range(min(17, len(xy))) if _valid(i)) < min_valid_kps:
        return
    for a, b in _COCO17_EDGES:
        if _valid(a) and _valid(b):
            x1, y1 = int(xy[a, 0]), int(xy[a, 1])
            x2, y2 = int(xy[b, 0]), int(xy[b, 1])
            cv2.line(bgr, (x1, y1), (x2, y2), _COLOR_LINE, 2, cv2.LINE_AA)
    for i in range(min(17, xy.shape[0])):
        if _valid(i):
            cv2.circle(bgr, (int(xy[i, 0]), int(xy[i, 1])), 4, _kp_color(i), -1, cv2.LINE_AA)


class PoseSmoother:
    def __init__(self, alpha: float = 0.5, match_iou: float = 0.3):
        self.alpha = alpha
        self.match_iou = match_iou
        self._prev: list = []

    @staticmethod
    def _extract_kps(pose: dict):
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
    def _bbox_of(pose: dict, person) -> tuple[float, float, float, float]:
        if isinstance(person, dict) and person.get("bbox") and len(person["bbox"]) >= 4:
            bb = person["bbox"]
            return (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
        xy, cf = PoseSmoother._extract_kps(pose)
        valid = cf > 0.1
        if not valid.any():
            return (0.0, 0.0, 0.0, 0.0)
        pts = xy[valid]
        return (float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max()))

    def smooth(self, poses: list, persons: list | None) -> list:
        if not poses:
            self._prev = []
            return poses
        persons_list = list(persons) if persons else []
        while len(persons_list) < len(poses):
            persons_list.append(None)
        results = []
        new_prev = []
        used = set()
        for pose, person in zip(poses, persons_list):
            if not isinstance(pose, dict):
                results.append(pose)
                continue
            bbox = self._bbox_of(pose, person)
            xy, cf = self._extract_kps(pose)
            best_idx, best_iou = -1, self.match_iou
            for i, (pb, *_ ) in enumerate(self._prev):
                if i in used:
                    continue
                v = _iou_xyxy(bbox, pb)
                if v > best_iou:
                    best_iou, best_idx = v, i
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
                    skp["x"], skp["y"] = float(xy[j, 0]), float(xy[j, 1])
                new_kps.append(skp)
            sp["keypoints"] = new_kps
            results.append(sp)
            new_prev.append((bbox, xy, cf))
        self._prev = new_prev
        return results


def _reencode_h264(src: Path, fps: float) -> None:
    tmp = src.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-i", str(src), "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-r", str(fps), "-vsync", "cfr", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp),
    ]
    try:
        subprocess.run(cmd, check=True)
        tmp.replace(src)
    except (subprocess.CalledProcessError, FileNotFoundError):
        if tmp.exists():
            tmp.unlink()


def _import_video_pose_detector():
    sys.path.insert(0, "/workspace/XIITotalEngine/samples/rfdetr_rtmpose_integration")
    from video_pose_detection import VideoPoseDetector  # type: ignore
    return VideoPoseDetector


def main() -> int:
    ap = argparse.ArgumentParser(description="Fall off (사다리에서 떨어짐) 궤적 기반 감지")
    ap.add_argument("--rfdetr-engine", type=str, default=DEFAULT_RFDETR_ENGINE)
    ap.add_argument("--rtmpose-engine", type=str, default=DEFAULT_RTMPOSE_ENGINE)
    ap.add_argument("--video", type=str, default=DEFAULT_VIDEO)
    ap.add_argument("--output-dir", type=str, default="")
    ap.add_argument("--start-seconds", type=float, default=0.0)
    ap.add_argument("--end-seconds", type=float, default=0.0)
    ap.add_argument("--skip-frames", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--safe-gif", type=str, default=DEFAULT_SAFE_GIF)
    ap.add_argument("--alarm-gif", type=str, default=DEFAULT_ALARM_GIF)
    ap.add_argument("--gif-size", type=int, default=240)
    ap.add_argument("--gif-margin", type=int, default=15)
    ap.add_argument("--gif-fps", type=float, default=25.0)
    ap.add_argument("--alarm-min-seconds", type=float, default=5.0)
    ap.add_argument("--track-iou", type=float, default=0.3)
    ap.add_argument("--track-max-age-frames", type=int, default=30)
    ap.add_argument("--dedup-person-iou", type=float, default=0.7)
    ap.add_argument("--draw-boxes", action="store_true")
    ap.add_argument("--smooth-alpha", type=float, default=0.5)
    ap.add_argument("--velocity-threshold", type=float, default=250.0, help="아래 방향 속도 임계값 (px/s)")
    ap.add_argument("--min-frames", type=int, default=4, help="속도 임계값 이상 유지 프레임 수")
    ap.add_argument("--falloff-cooldown-sec", type=float, default=5.0)
    ap.add_argument("--log-file", type=str, default="")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--red-overlay-on-alarm", action="store_true")
    ap.add_argument("--red-overlay-alpha", type=float, default=0.35)
    ap.add_argument("--kp-conf", type=float, default=0.25)
    args = ap.parse_args()

    video = Path(_maybe_remap_root_xaiva_to_workspace(args.video))
    rfdetr_engine = Path(_maybe_remap_root_xaiva_to_workspace(args.rfdetr_engine))
    rtmpose_engine = Path(_maybe_remap_root_xaiva_to_workspace(args.rtmpose_engine))
    if not video.is_file():
        raise FileNotFoundError(video)
    if not rfdetr_engine.is_file():
        raise FileNotFoundError(rfdetr_engine)
    if not rtmpose_engine.is_file():
        raise FileNotFoundError(rtmpose_engine)

    out_dir = Path(_maybe_remap_root_xaiva_to_workspace(args.output_dir)) if args.output_dir else Path("/workspace/output_jskim") / f"falloff_{video.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log_file) if args.log_file else out_dir / "falloff_debug.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "output_video.mp4" if not args.no_video else None

    safe_gif = GifIndicator(args.safe_gif, fps=float(args.gif_fps))
    alarm_gif = GifIndicator(args.alarm_gif, fps=float(args.gif_fps))
    VideoPoseDetector = _import_video_pose_detector()
    det = VideoPoseDetector(str(rfdetr_engine), str(rtmpose_engine), batch_size=int(args.batch_size))
    smoother = PoseSmoother(alpha=float(args.smooth_alpha))
    tracker = _SimpleIouTracker(iou_thr=float(args.track_iou), max_age=int(args.track_max_age_frames))
    fps_val = 30.0
    W, H = 1920, 1080

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video}")
    fps_val = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start_s = float(args.start_seconds)
    end_s = float(args.end_seconds) if args.end_seconds > 0 else None
    cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
    start_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)

    processed_fps = fps_val / max(1, int(args.skip_frames))
    falloff_tracker = FallOffTracker(
        velocity_threshold_px_per_sec=float(args.velocity_threshold),
        min_frames_above_threshold=int(args.min_frames),
        history_sec=1.0,
        cooldown_sec=float(args.falloff_cooldown_sec),
        fps=processed_fps,
    )

    writer = None
    if not args.no_video and out_path:
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), processed_fps, (W, H))

    last_alarm_t = -1e9
    frame_idx = start_frame
    processed = 0

    with open(log_path, "w", encoding="utf-8") as log_file:
        log_file.write(f"# Fall off log: {video}\n")
        log_file.write(f"# velocity_threshold={args.velocity_threshold} min_frames={args.min_frames}\n")
        log_file.flush()
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                t_sec = frame_idx / (fps_val if fps_val > 1e-6 else 30.0)
                if end_s is not None and t_sec > end_s:
                    break
                if (frame_idx - start_frame) % max(1, int(args.skip_frames)) != 0:
                    frame_idx += 1
                    continue

                persons = det.rf_detr.detect(frame)
                if not isinstance(persons, list):
                    persons = []
                persons = _dedup_person_dets_by_iou(persons, iou_thr=float(args.dedup_person_iou))
                poses = det.rtmpose.estimate(frame, persons)
                poses = smoother.smooth(poses, persons)

                dets_xyxy = []
                for p in persons:
                    bb = p.get("bbox") if isinstance(p, dict) else None
                    if bb and len(bb) >= 4:
                        x1, y1, x2, y2 = map(float, bb[:4])
                        dets_xyxy.append((x1, y1, x2, y2))
                tids = tracker.update(dets_xyxy)

                detections_for_falloff = []
                for i in range(len(dets_xyxy)):
                    tid = int(tids[i]) if i < len(tids) else -1
                    x1, y1, x2, y2 = dets_xyxy[i]
                    center_y = (y1 + y2) / 2.0
                    detections_for_falloff.append((tid, t_sec, center_y))

                alarm_active, events = falloff_tracker.update(detections_for_falloff, t_sec)
                if events:
                    last_alarm_t = t_sec
                alarm_on = (t_sec - last_alarm_t) <= float(args.alarm_min_seconds) and last_alarm_t > -1e8

                log_file.write(f"[frame {frame_idx} t={t_sec:.2f}] persons={len(dets_xyxy)} alarm_active={alarm_active} alarm_on={alarm_on}\n")
                log_file.flush()

                if not args.no_video and writer is not None:
                    viz = frame.copy()
                    if args.red_overlay_on_alarm and alarm_on:
                        alpha = max(0.0, min(1.0, float(args.red_overlay_alpha)))
                        red_layer = np.zeros_like(viz)
                        red_layer[:] = (0, 0, 255)
                        viz = cv2.addWeighted(red_layer, alpha, viz, 1.0 - alpha, 0)
                    if args.draw_boxes:
                        for (x1, y1, x2, y2) in dets_xyxy:
                            cv2.rectangle(viz, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    for pose in poses or []:
                        if isinstance(pose, dict):
                            _draw_pose_skeleton(viz, pose, kp_thr=float(args.kp_conf))
                    viz = _draw_status_card(viz, status_txt=("FALL OFF DETECTED" if alarm_on else "SAFE"))
                    icon = (alarm_gif if alarm_on else safe_gif).render(t_seconds=t_sec, size=int(args.gif_size))
                    _overlay_bgra(viz, icon, int(args.gif_margin), int(H - int(args.gif_size) - int(args.gif_margin)))
                    writer.write(viz)

                processed += 1
                frame_idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()

    print(f"[OK] Log: {log_path} (processed={processed})")
    if not args.no_video and out_path and out_path.exists():
        _reencode_h264(out_path, processed_fps)
        print(f"[OK] Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
