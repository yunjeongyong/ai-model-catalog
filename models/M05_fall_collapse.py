#!/usr/bin/env python3
"""
Falldown indicator (RF-DETR + RTMPose).

- Detect person with RF-DETR TensorRT engine
- Estimate COCO-17 pose with RTMPose TensorRT engine
- Determine fall-down using simple keypoint+aspect heuristics
- Overlay GIF indicator:
    - safe  -> Green Security Camera.gif
    - alarm -> Sos animation.gif

This script is a "recovery rebuild" into /root/xaiva/test_files after older samples were deleted.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


DEFAULT_RFDETR_ENGINE = "/workspace/XIITotalEngine/engines/rfdetr_person_safety.engine"
DEFAULT_RTMPOSE_ENGINE = "/workspace/XIITotalEngine/engines/rtmpose-m.engine"

DEFAULT_VIDEO = "/workspace/video/human-accident_fall-down_rgb_0027_cctv3.mp4"
DEFAULT_SAFE_GIF = "/workspace/video/animation/Green Security Camera.gif"
DEFAULT_ALARM_GIF = "/workspace/video/animation/Sos animation.gif"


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


def _draw_falldown_card(
    bgr: np.ndarray,
    *,
    total_persons: int,
    status_txt: str,
) -> np.ndarray:
    """
    Draw a top-left status card (similar style to run_helmet_wear_check.py).
    Shows detected person count + SAFE/ALARM status.
    """
    # Green accent for SAFE, red accent for ALARM
    is_alarm = str(status_txt).strip().upper() == "ALARM"
    accent_rgba = (255, 120, 80, 255) if is_alarm else (160, 220, 160, 255)  # RGBA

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

        title = "FALLDOWN STATUS"
        title_w, title_h = _text_size(title, font_title)
        r1_w, r1_h = _text_size("Persons:", font_label)
        v1_w, v1_h = _text_size(str(total_persons), font_value)
        r2_w, r2_h = _text_size("Status:", font_label)
        v2_txt = str(status_txt).strip().upper()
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

        # Title
        draw.text((x0 + pad_x, y0 + pad_y), title, font=font_title, fill=(230, 230, 230, 255))

        # Divider
        div_y = y0 + pad_y + title_h + divider_gap_top
        draw.line((x0 + 20, div_y, x1 - 20, div_y), fill=(255, 255, 255, 180), width=2)

        # Row 1: persons
        r1_y0 = div_y + divider_gap_bottom
        draw.text((x0 + pad_x, r1_y0), "Persons:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v1_w, r1_y0 - 4), f"{int(total_persons)}", font=font_value, fill=(255, 255, 255, 255))

        # Row 2: status
        r2_y0 = r1_y0 + max(r1_h, v1_h) + row_gap
        draw.text((x0 + pad_x, r2_y0), "Status:", font=font_label, fill=(200, 200, 200, 255))
        draw.text((x1 - pad_x - v2_w, r2_y0 - 4), v2_txt, font=font_value, fill=accent_rgba)

        out = Image.alpha_composite(base, overlay).convert("RGB")
        return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
    except Exception:
        # OpenCV fallback
        out = bgr.copy()
        cv2.rectangle(out, (20, 20), (520, 170), (25, 35, 40), -1)
        cv2.putText(out, "FALLDOWN STATUS", (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (230, 230, 230), 2)
        cv2.putText(out, f"Persons: {int(total_persons)}", (40, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        col = (0, 0, 255) if is_alarm else (0, 255, 0)
        cv2.putText(out, f"Status: {str(status_txt).strip().upper()}", (40, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2)
        return out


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


def _import_engine_falldown_processor():
    """
    Import XIITotalEngine's falldown event processor + types.
    This expects the XIITotalEngine interfaces to be available in the container at /workspace/XIITotalEngine.
    """
    sys.path.insert(0, "/workspace/XIITotalEngine/model_manager/interfaces")
    from CLOUD.E_Falldown.falldown_event_process import FalldownEventProcessor  # type: ignore
    from CLOUD.types import BBox, KeyPoint, PoseTrackingInfo  # type: ignore

    return FalldownEventProcessor, BBox, KeyPoint, PoseTrackingInfo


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


class _IouTrack:
    def __init__(self, tid: int, bbox_xyxy: tuple[float, float, float, float]):
        self.tid = int(tid)
        self.bbox_xyxy = bbox_xyxy
        self.age = 0  # frames since last match


class _SimpleIouTracker:
    """
    Lightweight IoU tracker just to provide stable track_id across frames.
    This is NOT used for detection; only to feed XIITotalEngine FalldownEventProcessor which is track_id-based.
    """

    def __init__(self, *, iou_thr: float = 0.3, max_age: int = 30):
        self.iou_thr = float(iou_thr)
        self.max_age = int(max_age)
        self._next_id = 1
        self._tracks: dict[int, _IouTrack] = {}

    def update(self, dets_xyxy: list[tuple[float, float, float, float]]) -> list[int]:
        # Age existing tracks
        for tr in self._tracks.values():
            tr.age += 1

        track_ids = list(self._tracks.keys())
        unmatched_tracks = set(track_ids)
        unmatched_dets = set(range(len(dets_xyxy)))
        det_to_tid: dict[int, int] = {}

        # Greedy IoU matching
        while unmatched_tracks and unmatched_dets:
            best_iou = -1.0
            best_tid = None
            best_di = None
            for tid in list(unmatched_tracks):
                tr = self._tracks[tid]
                for di in list(unmatched_dets):
                    iou = _iou_xyxy(tr.bbox_xyxy, dets_xyxy[di])
                    if iou > best_iou:
                        best_iou = iou
                        best_tid = tid
                        best_di = di
            if best_tid is None or best_di is None:
                break
            if best_iou < self.iou_thr:
                break
            # Match
            det_to_tid[best_di] = best_tid
            tr = self._tracks[best_tid]
            tr.bbox_xyxy = dets_xyxy[best_di]
            tr.age = 0
            unmatched_tracks.discard(best_tid)
            unmatched_dets.discard(best_di)

        # Create new tracks for unmatched dets
        for di in sorted(unmatched_dets):
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = _IouTrack(tid, dets_xyxy[di])
            det_to_tid[di] = tid

        # Prune old tracks
        for tid in list(self._tracks.keys()):
            if self._tracks[tid].age > self.max_age:
                del self._tracks[tid]

        # Output track id per detection (in detection order)
        out: list[int] = []
        for di in range(len(dets_xyxy)):
            out.append(int(det_to_tid.get(di, -1)))
        return out


class GifIndicator:
    def __init__(self, gif_path: str, fps: float = 25.0):
        from PIL import Image, ImageSequence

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


def _kp_xyc(pose: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    pose['keypoints'] is expected to be list of dicts:
      { 'x': float, 'y': float, 'confidence': float }
    """
    kps = pose.get("keypoints") or []
    xy = np.zeros((len(kps), 2), dtype=np.float32)
    cf = np.zeros((len(kps),), dtype=np.float32)
    for i, kp in enumerate(kps):
        xy[i, 0] = float(kp.get("x", 0.0))
        xy[i, 1] = float(kp.get("y", 0.0))
        cf[i] = float(kp.get("confidence", 0.0))
    return xy, cf


def _falldown_simple(pose: dict, *, conf_thr: float = 0.3) -> bool:
    """
    Heuristic fall-down detection:
    - Requires keypoints (COCO-17): shoulders (5,6) + ankles (15,16)
    - Uses bbox aspect ratio and shoulder/ankle proximity
    """
    bbox = pose.get("bbox") or {}
    x = float(bbox.get("x", 0.0))
    y = float(bbox.get("y", 0.0))
    w = float(bbox.get("width", 0.0))
    h = float(bbox.get("height", 0.0))
    if w <= 1 or h <= 1:
        return False

    xy, cf = _kp_xyc(pose)
    if xy.shape[0] < 17:
        return False

    # body kp count sanity (exclude head 0~4)
    body_valid = int(np.sum((cf[5:] >= conf_thr) & (xy[5:, 0] > 0) & (xy[5:, 1] > 0)))
    if body_valid < 6:
        return False

    shoulders = []
    for idx in (5, 6):
        if cf[idx] >= conf_thr and xy[idx, 0] > 0 and xy[idx, 1] > 0:
            shoulders.append(xy[idx])
    ankles = []
    for idx in (15, 16):
        if cf[idx] >= conf_thr and xy[idx, 0] > 0 and xy[idx, 1] > 0:
            ankles.append(xy[idx])
    if not shoulders or not ankles:
        return False

    sh = np.mean(np.stack(shoulders, axis=0), axis=0)
    an = np.mean(np.stack(ankles, axis=0), axis=0)
    dist = float(np.linalg.norm(sh - an))

    aspect = float(w / h)
    x_diff = float(abs(sh[0] - an[0]))
    y_diff = float(abs(sh[1] - an[1]))

    # Case 1: horizontal
    if aspect > 1.2 and y_diff < x_diff:
        return True
    # Case 2: compressed / square-ish and close
    diag = max(w, h)
    if 0.8 <= aspect <= 1.3 and (dist / diag) < 0.55:
        return True
    # Case 3: vertical but projected close
    if aspect < 0.9 and dist < h * 0.45:
        return True

    return False


def _import_video_pose_detector():
    # Import from XIITotalEngine samples
    sys.path.insert(0, "/workspace/XIITotalEngine/samples/rfdetr_rtmpose_integration")
    from video_pose_detection import VideoPoseDetector  # type: ignore

    return VideoPoseDetector


def main() -> int:
    ap = argparse.ArgumentParser(description="Falldown indicator (RF-DETR + RTMPose)")
    ap.add_argument("--rfdetr-engine", type=str, default=DEFAULT_RFDETR_ENGINE)
    ap.add_argument("--rtmpose-engine", type=str, default=DEFAULT_RTMPOSE_ENGINE)
    ap.add_argument("--video", type=str, default=DEFAULT_VIDEO)
    ap.add_argument("--output-dir", type=str, default="")

    ap.add_argument("--start-seconds", type=float, default=0.0, help="Start time in seconds (default: 0 = from beginning)")
    ap.add_argument("--end-seconds", type=float, default=0.0, help="End time in seconds (default: 0 = until end)")
    ap.add_argument("--skip-frames", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=8)

    ap.add_argument("--safe-gif", type=str, default=DEFAULT_SAFE_GIF)
    ap.add_argument("--alarm-gif", type=str, default=DEFAULT_ALARM_GIF)
    ap.add_argument("--gif-size", type=int, default=240)
    ap.add_argument("--gif-margin", type=int, default=15)
    ap.add_argument("--gif-fps", type=float, default=25.0)

    ap.add_argument("--alarm-min-seconds", type=float, default=5.0, help="UI hold seconds for alarm GIF (does not affect detection)")
    ap.add_argument("--kp-conf", type=float, default=0.4, help="Keypoint confidence threshold for falldown logic (XIITotalEngine default: 0.4)")
    ap.add_argument(
        "--limit-time-falldown-s",
        type=float,
        default=1.4,
        help="Falldown window/cooldown parameter (seconds). Required pose-hold is ~0.7*limit_time.",
    )
    ap.add_argument("--falldown-fps", type=float, default=0.0, help="Override fps used by falldown processor (0=use processed fps)")
    ap.add_argument("--track-iou", type=float, default=0.3, help="IoU threshold for simple person tracking (track_id assignment)")
    ap.add_argument("--track-max-age-frames", type=int, default=30, help="Track max age in frames without match")
    ap.add_argument("--draw-boxes", action="store_true")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    rfdetr_engine = Path(_maybe_remap_root_xaiva_to_workspace(args.rfdetr_engine))
    rtmpose_engine = Path(_maybe_remap_root_xaiva_to_workspace(args.rtmpose_engine))
    video = Path(_maybe_remap_root_xaiva_to_workspace(args.video))

    if not rfdetr_engine.exists():
        raise FileNotFoundError(rfdetr_engine)
    if not rtmpose_engine.exists():
        raise FileNotFoundError(rtmpose_engine)
    if not video.exists():
        raise FileNotFoundError(video)

    out_dir = Path(_maybe_remap_root_xaiva_to_workspace(args.output_dir)) if args.output_dir else None
    if out_dir is None:
        out_dir = Path("/workspace/output") / f"falldown_{video.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "output_video.mp4"

    safe_gif = GifIndicator(args.safe_gif, fps=float(args.gif_fps))
    alarm_gif = GifIndicator(args.alarm_gif, fps=float(args.gif_fps))

    VideoPoseDetector = _import_video_pose_detector()
    det = VideoPoseDetector(str(rfdetr_engine), str(rtmpose_engine), batch_size=int(args.batch_size))

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    start_s = float(args.start_seconds)
    end_s: Optional[float] = float(args.end_seconds) if args.end_seconds > 0 else None
    if end_s is not None and end_s <= start_s:
        raise ValueError("--end-seconds must be > --start-seconds (or <=0 to disable)")

    cap.set(cv2.CAP_PROP_POS_MSEC, start_s * 1000.0)
    start_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES) or 0)

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps / max(1, int(args.skip_frames)), (W, H))

    # Logger for XIITotalEngine processor
    logger = logging.getLogger("run_pose_falldown_indicator")
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(h)
    logger.setLevel(logging.DEBUG if bool(args.debug) else logging.INFO)

    FalldownEventProcessor, BBox, KeyPoint, PoseTrackingInfo = _import_engine_falldown_processor()
    processed_fps = (fps / max(1, int(args.skip_frames))) if float(args.falldown_fps) <= 0 else float(args.falldown_fps)
    processor = FalldownEventProcessor(
        logger,
        limit_time_falldown_s=float(args.limit_time_falldown_s),
        fps=float(processed_fps),
        movement_threshold_ratio=0.1,
    )
    # Align keypoint confidence threshold to CLI
    processor.confidence_threshold = float(args.kp_conf)

    # Track IDs for processor's sliding window logic
    tracker = _SimpleIouTracker(iou_thr=float(args.track_iou), max_age=int(args.track_max_age_frames))

    last_alarm_t = -1e9
    frame_idx = start_frame
    processed = 0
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

            # Assign track_ids based on detection bboxes (for XIITotalEngine falldown processor)
            dets_xyxy: list[tuple[float, float, float, float]] = []
            det_scores: list[float] = []
            for p in persons:
                bb = p.get("bbox") if isinstance(p, dict) else None
                if not bb or len(bb) < 4:
                    continue
                x1, y1, x2, y2 = map(float, bb[:4])
                dets_xyxy.append((x1, y1, x2, y2))
                det_scores.append(float(p.get("confidence", 1.0)) if isinstance(p, dict) else 1.0)

            tids = tracker.update(dets_xyxy)

            # Build PoseTrackingInfo list (match pose by index; rtmpose.estimate uses same person list order)
            pose_infos: list[PoseTrackingInfo] = []
            for i in range(min(len(poses), len(dets_xyxy), len(tids))):
                tid = int(tids[i])
                x1, y1, x2, y2 = dets_xyxy[i]
                tb = BBox(x=int(x1), y=int(y1), width=int(x2 - x1), height=int(y2 - y1))

                pose = poses[i] if isinstance(poses[i], dict) else {}
                pb0 = pose.get("bbox") if isinstance(pose, dict) else None
                if isinstance(pb0, dict):
                    pb = BBox(
                        x=int(pb0.get("x", int(x1))),
                        y=int(pb0.get("y", int(y1))),
                        width=int(pb0.get("width", int(x2 - x1))),
                        height=int(pb0.get("height", int(y2 - y1))),
                    )
                else:
                    pb = tb

                kps0 = pose.get("keypoints") if isinstance(pose, dict) else None
                kps: list[KeyPoint] = []
                if isinstance(kps0, list):
                    for kp in kps0[:17]:
                        if not isinstance(kp, dict):
                            continue
                        kps.append(
                            KeyPoint(
                                x=float(kp.get("x", 0.0)),
                                y=float(kp.get("y", 0.0)),
                                confidence=float(kp.get("confidence", 0.0)),
                            )
                        )
                # Pad to 17 to avoid invalid_keypoint_count
                while len(kps) < 17:
                    kps.append(KeyPoint(x=0.0, y=0.0, confidence=0.0))

                score = float(det_scores[i]) if i < len(det_scores) else 1.0
                pose_infos.append(
                    PoseTrackingInfo(
                        track_id=tid,
                        class_id=0,
                        score=score,
                        track_bbox=tb,
                        is_detected=True,
                        pose_bbox=pb,
                        keypoints=kps,
                        keypoint_overall_confidence=float(pose.get("overall_confidence", 0.0)) if isinstance(pose, dict) else 0.0,
                        pose_matched=True,
                        person_id=int(pose.get("person_id", i)) if isinstance(pose, dict) else i,
                    )
                )

            # Run XIITotalEngine falldown logic (sliding window + stationary + cooldown)
            channel_id = "0"
            events = processor.process_channel_events(
                channel_id=channel_id,
                pose_detections=pose_infos,
                frame_count=int(frame_idx),
                timestamp=float(t_sec),
                frame_width=int(W),
                frame_height=int(H),
            )

            # For indicator UI: show alarm when processor window condition is satisfied (even if cooldown prevents re-event)
            alarm_active = False
            st = processor.channel_states.get(channel_id)
            if st is not None:
                for window in st.track_windows.values():
                    if len(window) >= processor.min_detection_frames and sum(window) >= processor.min_detection_frames:
                        alarm_active = True
                        break
            if alarm_active:
                last_alarm_t = t_sec
                if args.debug and events:
                    logger.info(f"[FALL] t={t_sec:.2f} events={len(events)} reason={events[0].get('reason','')}")

            alarm_on = (t_sec - last_alarm_t) <= float(args.alarm_min_seconds) and last_alarm_t > -1e8

            viz = frame.copy()
            if args.draw_boxes:
                for person in persons:
                    x1, y1, x2, y2 = map(int, person["bbox"])
                    cv2.rectangle(viz, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Top-left card (person count + SAFE/ALARM)
            viz = _draw_falldown_card(
                viz,
                total_persons=1,
                status_txt=("ALARM" if alarm_on else "SAFE"),
            )

            icon_size = int(args.gif_size)
            margin = int(args.gif_margin)
            icon = (alarm_gif if alarm_on else safe_gif).render(t_seconds=t_sec, size=icon_size)
            # Place at bottom-left (original behavior)
            _overlay_bgra(viz, icon, int(margin), int(H - icon_size - margin))

            writer.write(viz)
            processed += 1
            frame_idx += 1

    finally:
        cap.release()
        writer.release()

    print(f"[OK] Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


