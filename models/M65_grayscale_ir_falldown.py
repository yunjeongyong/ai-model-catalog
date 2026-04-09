#!/usr/bin/env python3
"""
넘어짐 감지 — YOLO 11s Pose + SAM3 사람 검출 (흑백 영상 전용).

- 흑백(Grayscale) 영상을 읽어 3채널 BGR로 변환 후 YOLO/SAM3 파이프라인 실행
- --force-gray: RGB 영상이라도 흑백으로 변환 후 처리
- 사람 bbox: YOLO Pose 전부 + SAM3 텍스트 프롬프트 "person" (누워 있는 사람까지 보강)
- SAM3로만 잡힌 bbox는 크롭 후 YOLO Pose로 키포인트 추정 (전체 좌표로 변환)
- 옵션 --sam3-kickboard-prompt: 킥보드(등)를 SAM으로 따로 검출해 사람 마스크에서 빼서 bbox가 안정화됨
- 옵션 --sam3-kickboard-video: 킥보드 검출을 비디오 predictor로 전 프레임 전파해 사용 (노트북 방식, 일관성 향상)
- 넘어짐 판정·알람·시각화: run_pose_falldown_indicator_yolo.py 와 동일 (ROI, FalldownEventProcessor 등)

Usage:
  python run_pose_falldown_indicator_sam3_gray.py --video /path/to/gray_video.mp4
  python run_pose_falldown_indicator_sam3_gray.py --video /path/to/rgb_video.mp4 --force-gray
  python run_pose_falldown_indicator_sam3_gray.py --video /path/to/video.mp4 --sam3-every 2 --sam3-hold-frames 5
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import GifIndicator, draw_status_card, load_polygon_scaled, maybe_remap_path, overlay_bgra, point_in_poly

from run_pose_falldown_indicator_yolo import (
    _as_numpy,
    _draw_pose_skeleton,
    _extract_pose_keypoints,
    _SimpleIouTracker,
    _detect_falldown_relaxed,
    _import_engine_falldown,
    _import_yolo,
    _iou_xyxy,
    _maybe_remap,
)

DEFAULT_POSE_WEIGHTS = "/workspace/yolo11s-pose.pt"
DEFAULT_VIDEO = "/workspace/video/human-accident_fall-down_rgb_0499_cctv3.mp4"
DEFAULT_SAFE_GIF = "/workspace/video/animation/Green Security Camera.gif"
DEFAULT_ALARM_GIF = "/workspace/video/animation/Sos animation.gif"
SAM3_PERSON_PROMPT = "person"


def _ensure_bgr(frame: np.ndarray, force_gray: bool = False) -> np.ndarray:
    """프레임이 1채널(흑백)이면 3채널 BGR로 변환.
    force_gray=True이면 3채널 입력도 먼저 흑백으로 변환 후 다시 3채널로."""
    if force_gray and frame.ndim == 3 and frame.shape[2] == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if frame.ndim == 2 or (frame.ndim == 3 and frame.shape[2] == 1):
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    return frame


def _sanitize_keypoints(
    all_xy: np.ndarray,
    all_cf: np.ndarray | None,
    boxes: list[tuple[float, float, float, float]],
    bbox_margin: float = 0.15,
) -> tuple[np.ndarray, np.ndarray]:
    """bbox 밖에 있는 키포인트의 conf를 0으로 만들어 그리지 않게 함.
    bbox_margin: bbox를 이 비율만큼 확장해서 판단 (약간의 여유)."""
    n = min(len(boxes), all_xy.shape[0])
    out_cf = all_cf.copy() if all_cf is not None else np.zeros((n, 17), dtype=np.float32)
    for i in range(n):
        x1, y1, x2, y2 = boxes[i]
        bw, bh = x2 - x1, y2 - y1
        mx, my = bw * bbox_margin, bh * bbox_margin
        ex1, ey1 = x1 - mx, y1 - my
        ex2, ey2 = x2 + mx, y2 + my
        for j in range(min(17, all_xy.shape[1])):
            px, py = float(all_xy[i, j, 0]), float(all_xy[i, j, 1])
            if px < ex1 or px > ex2 or py < ey1 or py > ey2:
                out_cf[i, j] = 0.0
            if px <= 0 and py <= 0:
                out_cf[i, j] = 0.0
    return all_xy, out_cf


class _KeypointSmoother:
    """트랙 ID 별로 키포인트를 EMA 스무딩 + 제한적 캐리오버.
    현재 프레임에서 키포인트가 부족하면 이전 키포인트를 bbox 이동량 보정 후 유지.
    캐리오버는 max_carry 프레임까지만 허용, confidence는 carry_decay로 빠르게 감쇠."""

    def __init__(
        self,
        alpha: float = 0.5,
        min_valid_kp: int = 3,
        kp_conf_th: float = 0.2,
        carry_decay: float = 0.55,
        max_carry: int = 8,
    ):
        self._alpha = alpha
        self._min_valid = min_valid_kp
        self._kp_conf_th = kp_conf_th
        self._carry_decay = carry_decay
        self._max_carry = max_carry
        self._prev_xy: dict[int, np.ndarray] = {}
        self._prev_cf: dict[int, np.ndarray] = {}
        self._prev_box: dict[int, tuple[float, float, float, float]] = {}
        self._carry_count: dict[int, int] = {}

    def smooth(
        self,
        all_xy: np.ndarray,
        all_cf: np.ndarray | None,
        boxes: list[tuple[float, float, float, float]],
        tids: list[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """all_xy: (N,17,2), all_cf: (N,17) → 스무딩/캐리오버된 결과 반환."""
        n = min(len(boxes), all_xy.shape[0], len(tids))
        out_xy = all_xy.copy()
        out_cf = all_cf.copy() if all_cf is not None else np.zeros((n, 17), dtype=np.float32)
        a = self._alpha
        seen: set[int] = set()

        for i in range(n):
            tid = tids[i]
            seen.add(tid)
            cur_xy = all_xy[i]
            cur_cf = all_cf[i] if all_cf is not None and i < all_cf.shape[0] else np.zeros(17, dtype=np.float32)
            n_valid = int(np.sum(cur_cf[5:17] >= self._kp_conf_th))
            box = boxes[i]

            prev_xy = self._prev_xy.get(tid)
            prev_cf = self._prev_cf.get(tid)
            prev_box = self._prev_box.get(tid)
            carry_n = self._carry_count.get(tid, 0)

            if n_valid >= self._min_valid:
                if prev_xy is not None:
                    mask = (cur_cf >= self._kp_conf_th).astype(np.float32)[:, np.newaxis]
                    out_xy[i] = mask * (a * cur_xy + (1 - a) * prev_xy) + (1 - mask) * prev_xy
                    out_cf[i] = np.where(cur_cf >= self._kp_conf_th, cur_cf, prev_cf * self._carry_decay) if prev_cf is not None else cur_cf
                else:
                    out_xy[i] = cur_xy
                    out_cf[i] = cur_cf
                self._prev_xy[tid] = out_xy[i].copy()
                self._prev_cf[tid] = out_cf[i].copy()
                self._prev_box[tid] = box
                self._carry_count[tid] = 0
            elif prev_xy is not None and prev_box is not None and carry_n < self._max_carry:
                dx = (box[0] + box[2]) * 0.5 - (prev_box[0] + prev_box[2]) * 0.5
                dy = (box[1] + box[3]) * 0.5 - (prev_box[1] + prev_box[3]) * 0.5
                carried = prev_xy.copy()
                carried[:, 0] += dx
                carried[:, 1] += dy
                out_xy[i] = carried
                out_cf[i] = prev_cf * self._carry_decay if prev_cf is not None else cur_cf
                self._prev_xy[tid] = carried.copy()
                self._prev_cf[tid] = out_cf[i].copy()
                self._prev_box[tid] = box
                self._carry_count[tid] = carry_n + 1
            else:
                out_xy[i] = cur_xy
                out_cf[i] = cur_cf
                if n_valid > 0:
                    self._prev_xy[tid] = cur_xy.copy()
                    self._prev_cf[tid] = cur_cf.copy()
                    self._prev_box[tid] = box
                    self._carry_count[tid] = 0

        stale = [k for k in self._prev_xy if k not in seen]
        for k in stale:
            del self._prev_xy[k]
            self._prev_cf.pop(k, None)
            self._prev_box.pop(k, None)
            self._carry_count.pop(k, None)

        return out_xy, out_cf


class _BboxSmoother:
    """트랙 ID 별로 bbox 좌표를 EMA(지수이동평균)로 스무딩해 프레임 간 떨림 제거."""

    def __init__(self, alpha: float = 0.4):
        self._alpha = alpha
        self._prev: dict[int, tuple[float, float, float, float]] = {}

    def smooth(
        self,
        boxes: list[tuple[float, float, float, float]],
        tids: list[int],
    ) -> list[tuple[float, float, float, float]]:
        a = self._alpha
        out: list[tuple[float, float, float, float]] = []
        seen: set[int] = set()
        for box, tid in zip(boxes, tids):
            seen.add(tid)
            prev = self._prev.get(tid)
            if prev is None:
                self._prev[tid] = box
                out.append(box)
            else:
                sx1 = a * box[0] + (1 - a) * prev[0]
                sy1 = a * box[1] + (1 - a) * prev[1]
                sx2 = a * box[2] + (1 - a) * prev[2]
                sy2 = a * box[3] + (1 - a) * prev[3]
                smoothed = (sx1, sy1, sx2, sy2)
                self._prev[tid] = smoothed
                out.append(smoothed)
        stale = [k for k in self._prev if k not in seen]
        for k in stale:
            del self._prev[k]
        return out


def _trim_person_boxes_by_kickboard_masks(
    person_boxes: list[tuple[float, float, float, float]],
    person_masks: list[np.ndarray],
    kickboard_masks: list[np.ndarray],
    min_remain_ratio: float = 0.2,
    dilate_px: int = 8,
) -> list[tuple[float, float, float, float]]:
    """사람 마스크에서 킥보드 영역을 뺀 뒤 bbox 재계산. 남은 면적이 너무 작으면 원본 bbox 유지."""
    if not person_masks or not kickboard_masks:
        return person_boxes
    h, w = person_masks[0].shape[:2]
    kb_union = np.zeros((h, w), dtype=np.float32)
    for m in kickboard_masks:
        if m.shape[0] == h and m.shape[1] == w:
            kb_union = np.maximum(kb_union, np.asarray(m, dtype=np.float32))
    if dilate_px > 0:
        kernel = np.ones((dilate_px * 2 + 1, dilate_px * 2 + 1), dtype=np.uint8)
        kb_union = cv2.dilate((kb_union > 0.5).astype(np.uint8), kernel)
        kb_union = kb_union.astype(np.float32)
    out_boxes: list[tuple[float, float, float, float]] = []
    for i, (box, pmask) in enumerate(zip(person_boxes, person_masks)):
        if pmask.shape[0] != h or pmask.shape[1] != w:
            out_boxes.append(box)
            continue
        pm = np.asarray(pmask, dtype=np.float32)
        trimmed = pm * (1.0 - np.minimum(kb_union, 1.0))
        area_orig = np.clip(np.sum(pm > 0.5), 1, None)
        area_trim = np.sum(trimmed > 0.5)
        if area_trim < min_remain_ratio * area_orig:
            out_boxes.append(box)
            continue
        ys, xs = np.where(trimmed > 0.5)
        if len(xs) == 0:
            out_boxes.append(box)
            continue
        x1, y1 = float(xs.min()), float(ys.min())
        x2, y2 = float(xs.max()), float(ys.max())
        if (x2 - x1) < 20 or (y2 - y1) < 20:
            out_boxes.append(box)
            continue
        out_boxes.append((x1, y1, x2, y2))
    return out_boxes


def _precompute_kickboard_masks_video_predictor(
    video_path: str | Path,
    kickboard_prompt: str,
    sam3_lib_path: str,
    checkpoint_path: str | None,
) -> dict[int, list[np.ndarray]]:
    """노트북 방식: SAM3 비디오 predictor로 킥보드 텍스트 프롬프트를 0프레임에 넣고 전 프레임 전파해 마스크 수집."""
    sys.path.insert(0, sam3_lib_path)
    from sam3.model_builder import build_sam3_video_predictor

    video_path = Path(maybe_remap_path(str(video_path)))
    if not video_path.exists():
        return {}
    path_str = str(video_path.resolve())
    t0 = time.time()
    print("[SAM3 video] Loading video predictor for kickboard precompute...")
    predictor = build_sam3_video_predictor(
        gpus_to_use=[0],
        checkpoint_path=checkpoint_path,
        strict_state_dict_loading=True,
    )
    print(f"[SAM3 video] Predictor loaded in {time.time()-t0:.1f}s")
    try:
        resp = predictor.handle_request(
            request=dict(type="start_session", resource_path=path_str)
        )
        session_id = resp["session_id"]
        predictor.handle_request(
            request=dict(
                type="add_prompt",
                session_id=session_id,
                frame_index=0,
                text=kickboard_prompt,
            )
        )
        out_by_frame = {}
        for r in predictor.handle_stream_request(
            request=dict(
                type="propagate_in_video",
                session_id=session_id,
                propagation_direction="forward",
            )
        ):
            fidx = r["frame_index"]
            outputs = r.get("outputs", {})
            masks_np = outputs.get("out_binary_masks")
            if masks_np is not None and getattr(masks_np, "size", 0) > 0:
                if not isinstance(masks_np, np.ndarray):
                    masks_np = np.asarray(masks_np)
                if masks_np.ndim == 3:
                    out_by_frame[fidx] = [
                        masks_np[i].astype(np.float32) for i in range(masks_np.shape[0])
                    ]
                else:
                    out_by_frame[fidx] = [np.asarray(masks_np, dtype=np.float32)]
            else:
                out_by_frame[fidx] = []
        predictor.handle_request(
            request=dict(type="close_session", session_id=session_id)
        )
        print(f"[SAM3 video] Kickboard masks precomputed for {len(out_by_frame)} frames in {time.time()-t0:.1f}s")
        return out_by_frame
    except Exception as e:
        logging.getLogger(__name__).warning(
            "SAM3 video predictor kickboard precompute failed: %s", e, exc_info=True
        )
        return {}
    finally:
        try:
            predictor.shutdown()
        except Exception:
            pass


def _interpolate_missing_boxes(
    boxes_by_frame: dict[int, list[tuple[float, float, float, float]]],
    max_gap: int = 60,
) -> dict[int, list[tuple[float, float, float, float]]]:
    """공백 프레임의 bbox를 앞뒤 프레임에서 선형 보간으로 채움.
    max_gap 이상 연속 공백이면 보간하지 않음 (사람이 사라진 것으로 판단)."""
    if not boxes_by_frame:
        return boxes_by_frame
    all_frames = sorted(boxes_by_frame.keys())
    min_f, max_f = all_frames[0], all_frames[-1]

    filled_frames = sorted(f for f in all_frames if boxes_by_frame[f])
    if len(filled_frames) < 2:
        return boxes_by_frame

    n_boxes_mode = max(len(boxes_by_frame[f]) for f in filled_frames)

    result = dict(boxes_by_frame)

    for idx in range(len(filled_frames) - 1):
        f_start = filled_frames[idx]
        f_end = filled_frames[idx + 1]
        gap = f_end - f_start - 1
        if gap <= 0 or gap > max_gap:
            continue
        b_start = boxes_by_frame[f_start]
        b_end = boxes_by_frame[f_end]
        n = min(len(b_start), len(b_end))
        if n == 0:
            continue
        for g in range(1, gap + 1):
            t = g / (gap + 1)
            interp: list[tuple[float, float, float, float]] = []
            for bi in range(n):
                x1 = b_start[bi][0] * (1 - t) + b_end[bi][0] * t
                y1 = b_start[bi][1] * (1 - t) + b_end[bi][1] * t
                x2 = b_start[bi][2] * (1 - t) + b_end[bi][2] * t
                y2 = b_start[bi][3] * (1 - t) + b_end[bi][3] * t
                interp.append((x1, y1, x2, y2))
            f_fill = f_start + g
            if f_fill not in result or not result[f_fill]:
                result[f_fill] = interp

    head_gap = filled_frames[0] - min_f
    if 0 < head_gap <= max_gap and boxes_by_frame[filled_frames[0]]:
        for f in range(min_f, filled_frames[0]):
            if f not in result or not result[f]:
                result[f] = list(boxes_by_frame[filled_frames[0]])

    tail_gap = max_f - filled_frames[-1]
    if 0 < tail_gap <= max_gap and boxes_by_frame[filled_frames[-1]]:
        for f in range(filled_frames[-1] + 1, max_f + 1):
            if f not in result or not result[f]:
                result[f] = list(boxes_by_frame[filled_frames[-1]])

    n_filled = sum(1 for f in range(min_f, max_f + 1) if result.get(f))
    n_interp = n_filled - len(filled_frames)
    if n_interp > 0:
        print(f"[SAM3 video] Interpolated {n_interp} gap frames (max_gap={max_gap})")
    return result


def _precompute_person_masks_video_predictor(
    video_path: str | Path,
    person_prompt: str,
    sam3_lib_path: str,
    checkpoint_path: str | None,
    min_box_size: int = 20,
) -> dict[int, list[tuple[float, float, float, float]]]:
    """SAM3 비디오 predictor로 사람 텍스트 프롬프트를 0프레임에 넣고 전 프레임 전파해 bbox 수집.
    프레임 간 시간적 일관성이 높아 bbox 깜빡임이 거의 없음."""
    sys.path.insert(0, sam3_lib_path)
    from sam3.model_builder import build_sam3_video_predictor

    video_path = Path(maybe_remap_path(str(video_path)))
    if not video_path.exists():
        return {}
    path_str = str(video_path.resolve())
    t0 = time.time()
    print(f"[SAM3 video] Loading video predictor for person tracking (prompt={person_prompt!r})...")
    predictor = build_sam3_video_predictor(
        gpus_to_use=[0],
        checkpoint_path=checkpoint_path,
        strict_state_dict_loading=True,
    )
    print(f"[SAM3 video] Predictor loaded in {time.time()-t0:.1f}s")
    try:
        resp = predictor.handle_request(
            request=dict(type="start_session", resource_path=path_str)
        )
        session_id = resp["session_id"]
        predictor.handle_request(
            request=dict(
                type="add_prompt",
                session_id=session_id,
                frame_index=0,
                text=person_prompt,
            )
        )
        out_by_frame: dict[int, list[tuple[float, float, float, float]]] = {}
        for r in predictor.handle_stream_request(
            request=dict(
                type="propagate_in_video",
                session_id=session_id,
                propagation_direction="forward",
            )
        ):
            fidx = r["frame_index"]
            outputs = r.get("outputs", {})
            masks_np = outputs.get("out_binary_masks")
            boxes: list[tuple[float, float, float, float]] = []
            if masks_np is not None and getattr(masks_np, "size", 0) > 0:
                if not isinstance(masks_np, np.ndarray):
                    masks_np = np.asarray(masks_np)
                if masks_np.ndim == 2:
                    masks_np = masks_np[np.newaxis, ...]
                for i in range(masks_np.shape[0]):
                    mask = masks_np[i]
                    ys, xs = np.where(mask > 0.5)
                    if len(xs) == 0:
                        continue
                    x1, y1 = float(xs.min()), float(ys.min())
                    x2, y2 = float(xs.max()), float(ys.max())
                    if (x2 - x1) >= min_box_size and (y2 - y1) >= min_box_size:
                        boxes.append((x1, y1, x2, y2))
            out_by_frame[fidx] = boxes
        predictor.handle_request(
            request=dict(type="close_session", session_id=session_id)
        )
        n_with_boxes = sum(1 for v in out_by_frame.values() if v)
        out_by_frame = _interpolate_missing_boxes(out_by_frame)
        n_after = sum(1 for v in out_by_frame.values() if v)
        print(f"[SAM3 video] Person boxes precomputed for {len(out_by_frame)} frames "
              f"({n_with_boxes} raw → {n_after} after interpolation) in {time.time()-t0:.1f}s")
        return out_by_frame
    except Exception as e:
        logging.getLogger(__name__).warning(
            "SAM3 video predictor person precompute failed: %s", e, exc_info=True
        )
        return {}
    finally:
        try:
            predictor.shutdown()
        except Exception:
            pass


class Sam3PersonDetectorGray:
    """SAM3 텍스트 프롬프트 'person'으로 사람 bbox 검출 (흑백 영상 호환).

    흑백(1채널) 또는 BGR 프레임을 받아 내부적으로 3채널 RGB로 변환 후 SAM3 실행."""

    def __init__(self, checkpoint_path: str | None, sam3_lib_path: str, conf_th: float = 0.35, prompt: str = "person"):
        sys.path.insert(0, sam3_lib_path)
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        print("[SAM3] Loading model (person detection, grayscale mode)...")
        t0 = time.time()
        self._model = build_sam3_image_model(
            checkpoint_path=checkpoint_path or None,
            load_from_HF=(not (checkpoint_path and str(checkpoint_path).strip())),
        )
        self._processor = Sam3Processor(self._model)
        self.conf_th = conf_th
        self._prompt = (prompt or "person").strip()
        print(f"[SAM3] Model loaded in {time.time()-t0:.1f}s")

    def _to_rgb_pil(self, frame: np.ndarray):
        """흑백 또는 BGR 프레임 → RGB PIL Image."""
        from PIL import Image

        if frame.ndim == 2 or (frame.ndim == 3 and frame.shape[2] == 1):
            if frame.ndim == 3:
                frame = frame[:, :, 0]
            rgb = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def detect(self, frame: np.ndarray) -> list[tuple[float, float, float, float]]:
        pil = self._to_rgb_pil(frame)
        state = self._processor.set_image(pil)
        boxes: list[tuple[float, float, float, float]] = []
        try:
            out = self._processor.set_text_prompt(state=state, prompt=self._prompt)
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
                if (x2 - x1) < 20 or (y2 - y1) < 20:
                    continue
                boxes.append((float(x1), float(y1), float(x2), float(y2)))
        except Exception:
            pass
        return boxes

    def detect_boxes_and_masks(
        self, frame: np.ndarray
    ) -> tuple[list[tuple[float, float, float, float]], list[np.ndarray]]:
        """사람 bbox와 마스크 리스트 반환. 마스크는 (H,W) float, 0~1."""
        pil = self._to_rgb_pil(frame)
        state = self._processor.set_image(pil)
        boxes: list[tuple[float, float, float, float]] = []
        out_masks: list[np.ndarray] = []
        try:
            out = self._processor.set_text_prompt(state=state, prompt=self._prompt)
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
                mask = np.asarray(mask, dtype=np.float32)
                ys, xs = np.where(mask > 0.5)
                if len(xs) == 0:
                    continue
                x1, y1 = int(xs.min()), int(ys.min())
                x2, y2 = int(xs.max()), int(ys.max())
                if (x2 - x1) < 20 or (y2 - y1) < 20:
                    continue
                boxes.append((float(x1), float(y1), float(x2), float(y2)))
                out_masks.append(mask)
        except Exception:
            pass
        return boxes, out_masks


NUM_KP = 17


def _load_bbox_log(path: str) -> dict[int, list[dict]]:
    """bbox 로그 JSON 로드. 반환: frame_idx -> [{"box": [x1,y1,x2,y2], "track_id": int, "keypoints": [[x,y],...], "kp_conf": [...]}, ...]"""
    p = Path(maybe_remap_path(path))
    data = json.loads(p.read_text(encoding="utf-8"))
    by_frame: dict[int, list[dict]] = {}
    for ent in data.get("frames", []):
        idx = int(ent.get("frame_idx", len(by_frame)))
        by_frame[idx] = ent.get("detections", [])
    return by_frame


def _to_pose_17(xy: np.ndarray, cf: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """(K,2) / (K,) 를 (17,2) / (17,) 로 패딩 또는 슬라이스."""
    xy = np.asarray(xy, dtype=np.float32)
    if xy.ndim != 2 or xy.shape[1] < 2:
        return np.zeros((NUM_KP, 2), dtype=np.float32), np.zeros(NUM_KP, dtype=np.float32)
    k = min(xy.shape[0], NUM_KP)
    out_xy = np.zeros((NUM_KP, 2), dtype=np.float32)
    out_xy[:k] = xy[:k, :2]
    if cf is not None:
        cf = np.asarray(cf, dtype=np.float32).ravel()
        out_cf = np.zeros(NUM_KP, dtype=np.float32)
        out_cf[:min(len(cf), NUM_KP)] = cf[:NUM_KP]
    else:
        out_cf = np.zeros(NUM_KP, dtype=np.float32)
    return out_xy, out_cf


def _pose_on_crop(
    pose_model,
    frame: np.ndarray,
    x1: int, y1: int, x2: int, y2: int,
    pad: int = 20,
    imgsz: int = 640,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """bbox 크롭(패딩) 후 YOLO Pose 실행, 키포인트를 전체 프레임 좌표로 반환.
    frame은 3채널 BGR이어야 함 (_ensure_bgr 적용 후)."""
    h, w = frame.shape[:2]
    x1p = max(0, int(x1) - pad)
    y1p = max(0, int(y1) - pad)
    x2p = min(w, int(x2) + pad)
    y2p = min(h, int(y2) + pad)
    crop = frame[y1p:y2p, x1p:x2p]
    if crop.size == 0:
        return None, None
    res = pose_model.predict(source=crop, imgsz=imgsz, conf=0.2, verbose=False)
    xy, cf = _extract_pose_keypoints(res[0]) if res and res[0] is not None else (None, None)
    if xy is None or xy.ndim != 3 or xy.shape[0] == 0:
        return None, None
    xy = xy[0].copy()
    cf = cf[0].copy() if cf is not None and cf.size > 0 else None
    xy[:, 0] += float(x1p)
    xy[:, 1] += float(y1p)
    return xy, cf


def main() -> int:
    ap = argparse.ArgumentParser(description="넘어짐 감지 (YOLO Pose + SAM3 사람 검출) — 흑백 영상 전용")
    ap.add_argument("--pose-weights", type=str, default=DEFAULT_POSE_WEIGHTS)
    ap.add_argument("--video", type=str, default=DEFAULT_VIDEO)
    ap.add_argument("--output-dir", type=str, default="")
    ap.add_argument("--safe-gif", type=str, default=DEFAULT_SAFE_GIF)
    ap.add_argument("--alarm-gif", type=str, default=DEFAULT_ALARM_GIF)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--pose-conf", type=float, default=0.4)
    ap.add_argument("--gif-size", type=int, default=144)
    ap.add_argument("--gif-fps", type=float, default=25.0)
    ap.add_argument("--alarm-hold-seconds", type=float, default=2.0)
    ap.add_argument("--limit-time-falldown-s", type=float, default=1.4)
    ap.add_argument("--min-detection-frames", type=int, default=8)
    ap.add_argument("--track-iou", type=float, default=0.3)
    ap.add_argument("--track-max-age-frames", type=int, default=30)
    ap.add_argument("--custom-kp-conf", type=float, default=0.25)
    ap.add_argument("--custom-min-body-kp", type=int, default=4)
    ap.add_argument("--min-body-kp-to-include", type=int, default=4)
    ap.add_argument("--min-kp-conf-to-include", type=float, default=0.25)
    ap.add_argument("--no-crouch-as-falldown", action="store_true")
    ap.add_argument("--draw-boxes", action="store_true", default=True)
    ap.add_argument("--no-draw-boxes", action="store_false", dest="draw_boxes")
    ap.add_argument("--red-overlay-on-alarm", action="store_true", default=True)
    ap.add_argument("--no-red-overlay-on-alarm", action="store_false", dest="red_overlay_on_alarm")
    ap.add_argument("--red-overlay-alpha", type=float, default=0.35)
    ap.add_argument("--skeleton-kp-conf", type=float, default=0.2)
    ap.add_argument("--skeleton-line-width", type=int, default=1)
    ap.add_argument("--skeleton-circle-radius", type=int, default=3)
    ap.add_argument("--ignore-roi-json", type=str, default="")
    ap.add_argument("--force-include-roi-json", type=str, default="")
    ap.add_argument("--no-video", action="store_true")

    ap.add_argument(
        "--force-gray",
        action="store_true",
        help="RGB 영상이라도 흑백으로 변환 후 처리. 흑백 CCTV 시뮬레이션 등에 사용.",
    )

    ap.add_argument(
        "--bbox-log",
        type=str,
        default="",
        help="프레임별 bbox+키포인트+track_id를 이 경로에 JSON으로 저장. 이후 편집해 --bbox-log-load로 재생 가능.",
    )
    ap.add_argument(
        "--bbox-log-load",
        type=str,
        default="",
        help="이 JSON에서 bbox/키포인트를 읽어 검출 없이 그리기만 함. 원하는 bbox만 남긴 로그 사용.",
    )
    ap.add_argument(
        "--bbox-label-coords",
        action="store_true",
        help="[일시적] bbox 라벨을 좌표(x1,y1,x2,y2)로 표시해 시각화.",
    )

    ap.add_argument("--sam3-lib", default="/workspace/third_party/sam3", help="SAM3 패키지 루트")
    ap.add_argument("--sam3-ckpt", default="", help="SAM3 체크포인트. 비우면 HF 자동 다운로드")
    ap.add_argument("--sam3-conf", type=float, default=0.35, help="SAM3 사람 검출 신뢰도")
    ap.add_argument("--sam3-every", type=int, default=2, help="SAM3 실행 간격 (프레임)")
    ap.add_argument("--sam3-hold-frames", type=int, default=5, help="SAM3 bbox 유지 프레임 수")
    ap.add_argument("--sam3-merge-iou", type=float, default=0.2, help="SAM bbox가 YOLO와 이 이상이면 중복으로 간주")
    ap.add_argument(
        "--sam3-kickboard-prompt",
        type=str,
        default="",
        help="킥보드(등) 영역을 SAM으로 따로 검출해 사람 bbox에서 제외. 비우면 미사용. 예: kickboard, scooter",
    )
    ap.add_argument(
        "--sam3-kickboard-video",
        action="store_true",
        help="킥보드를 비디오 predictor로 전 프레임 전파해 사용 (노트북 방식). --sam3-kickboard-prompt 필요.",
    )
    ap.add_argument(
        "--sam3-person-video",
        action="store_true",
        help="사람 검출을 SAM3 비디오 predictor로 전 프레임 전파 (bbox 깜빡임 제거, IR/흑백 영상 추천).",
    )
    ap.add_argument(
        "--bbox-smooth-alpha",
        type=float,
        default=0.0,
        help="bbox EMA 스무딩 강도. 0=미사용, 0.3=강한 스무딩, 0.5=보통, 1.0=스무딩 없음(원본). 0.3~0.5 추천.",
    )
    ap.add_argument(
        "--kp-smooth-alpha",
        type=float,
        default=0.0,
        help="키포인트 EMA 스무딩 강도. 0=미사용, 0.5=보통, 1.0=스무딩 없음. 끊길 때 0.4~0.6 추천.",
    )
    args = ap.parse_args()

    force_gray: bool = args.force_gray

    video = Path(maybe_remap_path(args.video))
    if not video.exists():
        raise FileNotFoundError(video)
    out_dir = Path(maybe_remap_path(args.output_dir)) if args.output_dir else Path("/workspace/output_jskim") / f"falldown_sam3_gray_{video.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "output_video.mp4" if not args.no_video else None

    FalldownEventProcessor, BBox, KeyPoint, PoseTrackingInfo = _import_engine_falldown()
    logger = logging.getLogger("run_pose_falldown_indicator_sam3_gray")
    if not logger.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(h)
    logger.setLevel(logging.INFO)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 흑백 영상인지 자동 감지 (첫 프레임 확인)
    ret_check, frame_check = cap.read()
    is_native_gray = False
    if ret_check:
        if frame_check.ndim == 2 or (frame_check.ndim == 3 and frame_check.shape[2] == 1):
            is_native_gray = True
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    if is_native_gray or force_gray:
        print(f"[GRAY] 흑백 모드 활성화 (native_gray={is_native_gray}, force_gray={force_gray})")
    else:
        print("[GRAY] 영상이 컬러(3채널)이지만 흑백 파이프라인으로 처리합니다. --force-gray 미지정 시 원본 채널 유지.")

    ignore_rois: list[np.ndarray] = []
    raw_ignore = getattr(args, "ignore_roi_json", "") or ""
    if raw_ignore:
        for p in [s.strip() for s in str(raw_ignore).split(",") if s.strip()]:
            ignore_rois.append(load_polygon_scaled(maybe_remap_path(p), frame_w=W, frame_h=H))
    force_include_rois: list[np.ndarray] = []
    raw_force = getattr(args, "force_include_roi_json", "") or ""
    if raw_force:
        for p in [s.strip() for s in str(raw_force).split(",") if s.strip()]:
            force_include_rois.append(load_polygon_scaled(maybe_remap_path(p), frame_w=W, frame_h=H))

    processor = FalldownEventProcessor(
        logger,
        limit_time_falldown_s=float(args.limit_time_falldown_s),
        fps=fps,
        movement_threshold_ratio=0.1,
    )
    processor.confidence_threshold = float(args.custom_kp_conf)
    processor.min_detection_frames = int(args.min_detection_frames)
    use_crouch = not args.no_crouch_as_falldown

    def _custom_detect(pose_info):
        return _detect_falldown_relaxed(
            pose_info,
            confidence_threshold=float(args.custom_kp_conf),
            min_body_keypoints=int(args.custom_min_body_kp),
            use_bbox_only_fallback=True,
            use_crouch_as_falldown=use_crouch,
        )
    processor.detect_falldown = _custom_detect

    YOLO = _import_yolo()
    pose_model = YOLO(_maybe_remap(args.pose_weights))
    tracker = _SimpleIouTracker(iou_thr=float(args.track_iou), max_age=int(args.track_max_age_frames))
    smooth_alpha = float(getattr(args, "bbox_smooth_alpha", 0.0))
    bbox_smoother = _BboxSmoother(alpha=smooth_alpha) if smooth_alpha > 0 else None
    kp_alpha = float(getattr(args, "kp_smooth_alpha", 0.0))
    kp_smoother = _KeypointSmoother(alpha=kp_alpha) if kp_alpha > 0 else None

    bbox_log_load_path = (getattr(args, "bbox_log_load", "") or "").strip()
    bbox_log_by_frame: dict[int, list[dict]] | None = _load_bbox_log(bbox_log_load_path) if bbox_log_load_path else None
    use_bbox_log_only = bbox_log_by_frame is not None

    sam3_lib = Path(args.sam3_lib)
    ckpt_raw = (getattr(args, "sam3_ckpt", "") or "").strip()
    if ckpt_raw:
        checkpoint_path = ckpt_raw
    else:
        checkpoint_path = None
        for candidate in [sam3_lib / "sam3.pt", sam3_lib / "checkpoints" / "sam3.pt", Path("/workspace/sam3/sam3.pt")]:
            if candidate.is_file():
                checkpoint_path = str(candidate)
                break
    sam3_person: Sam3PersonDetectorGray | None = None
    sam3_kickboard: Sam3PersonDetectorGray | None = None
    use_bbox_log_only = bool(bbox_log_load_path)
    kickboard_prompt = (getattr(args, "sam3_kickboard_prompt", "") or "").strip()
    kickboard_masks_by_frame: dict[int, list[np.ndarray]] | None = None
    person_video_boxes: dict[int, list[tuple[float, float, float, float]]] | None = None
    use_sam3_person_video = getattr(args, "sam3_person_video", False) and not use_bbox_log_only
    if use_sam3_person_video:
        person_video_boxes = _precompute_person_masks_video_predictor(
            video, SAM3_PERSON_PROMPT, str(sam3_lib), checkpoint_path
        )
    if kickboard_prompt and getattr(args, "sam3_kickboard_video", False) and not use_bbox_log_only:
        kickboard_masks_by_frame = _precompute_kickboard_masks_video_predictor(
            video, kickboard_prompt, str(sam3_lib), checkpoint_path
        )
    if not use_bbox_log_only and not use_sam3_person_video:
        sam3_person = Sam3PersonDetectorGray(
            checkpoint_path=checkpoint_path,
            sam3_lib_path=str(sam3_lib),
            conf_th=args.sam3_conf,
            prompt=getattr(args, "sam3_prompt", SAM3_PERSON_PROMPT) or "person",
        )
        if kickboard_prompt and kickboard_masks_by_frame is None:
            sam3_kickboard = Sam3PersonDetectorGray(
                checkpoint_path=checkpoint_path,
                sam3_lib_path=str(sam3_lib),
                conf_th=args.sam3_conf,
                prompt=kickboard_prompt,
            )

    safe_gif = GifIndicator(_maybe_remap(args.safe_gif), fps=float(args.gif_fps))
    alarm_gif = GifIndicator(_maybe_remap(args.alarm_gif), fps=float(args.gif_fps))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"avc1"), fps, (W, H)) if out_path else None

    bbox_log_path = (getattr(args, "bbox_log", "") or "").strip()
    bbox_log_accum: list[dict] | None = [] if bbox_log_path and not use_bbox_log_only else None

    if bbox_log_by_frame is not None:
        print(f"[bbox-log] Loaded {len(bbox_log_by_frame)} frames from {bbox_log_load_path}, drawing from log only.")

    last_alarm_t = -1e9
    frame_idx = 0
    channel_id = "0"
    last_sam3_boxes: list[tuple[float, float, float, float]] = []
    sam3_hold_left = 0
    merge_iou = float(getattr(args, "sam3_merge_iou", 0.2))
    sam3_hold = max(0, int(getattr(args, "sam3_hold_frames", 5)))

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = _ensure_bgr(frame, force_gray=force_gray)
            t_sec = frame_idx / max(fps, 1e-6)

            if use_bbox_log_only:
                dets = bbox_log_by_frame.get(frame_idx, [])
                person_boxes = []
                merged_xy = []
                merged_cf = []
                for d in dets:
                    box = d.get("box")
                    if box and len(box) >= 4:
                        person_boxes.append((float(box[0]), float(box[1]), float(box[2]), float(box[3])))
                    kp = d.get("keypoints", [])
                    kc = d.get("kp_conf", [])
                    if len(kp) >= NUM_KP and len(kc) >= NUM_KP:
                        merged_xy.append(np.array(kp[:NUM_KP], dtype=np.float32))
                        merged_cf.append(np.array(kc[:NUM_KP], dtype=np.float32))
                    else:
                        merged_xy.append(np.zeros((NUM_KP, 2), dtype=np.float32))
                        merged_cf.append(np.zeros(NUM_KP, dtype=np.float32))
                if merged_xy:
                    pose_xy = np.stack(merged_xy, axis=0)
                    pose_conf = np.stack(merged_cf, axis=0)
                else:
                    pose_xy = np.zeros((0, NUM_KP, 2), dtype=np.float32)
                    pose_conf = np.zeros((0, NUM_KP), dtype=np.float32)
                tids = [int(d.get("track_id", i)) for i, d in enumerate(dets)]
                if bbox_smoother is not None and person_boxes and tids:
                    person_boxes = bbox_smoother.smooth(person_boxes, tids)
                if person_boxes and pose_xy.shape[0] > 0:
                    pose_xy, pose_conf = _sanitize_keypoints(pose_xy, pose_conf, person_boxes)
                if kp_smoother is not None and person_boxes and tids and pose_xy.shape[0] > 0:
                    pose_xy, pose_conf = kp_smoother.smooth(pose_xy, pose_conf, person_boxes, tids)
            else:
                # 1) YOLO Pose 전체 프레임 (3채널 BGR 보장됨)
                pose_res = pose_model.predict(source=frame, imgsz=args.imgsz, conf=args.pose_conf, verbose=False)
                yolo_boxes: list[tuple[float, float, float, float]] = []
                pose_xy = None
                pose_conf = None
                if pose_res and pose_res[0].boxes is not None:
                    xyxy = _as_numpy(pose_res[0].boxes.xyxy)
                    if xyxy is not None and xyxy.ndim == 2:
                        for i in range(len(xyxy)):
                            yolo_boxes.append((float(xyxy[i, 0]), float(xyxy[i, 1]), float(xyxy[i, 2]), float(xyxy[i, 3])))
                    pose_xy, pose_conf = _extract_pose_keypoints(pose_res[0])
                if pose_xy is not None:
                    pose_xy = np.squeeze(pose_xy)
                    if pose_conf is not None:
                        pose_conf = np.squeeze(pose_conf)
                    if pose_xy.ndim == 2:
                        pose_xy = pose_xy[np.newaxis, ...]
                        if pose_conf is not None:
                            pose_conf = pose_conf[np.newaxis, ...]

                # 2) SAM3 사람
                if person_video_boxes is not None:
                    last_sam3_boxes = person_video_boxes.get(frame_idx, [])
                elif frame_idx % max(1, args.sam3_every) == 0:
                    if kickboard_masks_by_frame is not None:
                        person_boxes_sam, person_masks = sam3_person.detect_boxes_and_masks(frame)
                        kb_masks = kickboard_masks_by_frame.get(frame_idx, [])
                        last_sam3_boxes = _trim_person_boxes_by_kickboard_masks(
                            person_boxes_sam, person_masks, kb_masks
                        )
                    elif sam3_kickboard is not None:
                        person_boxes_sam, person_masks = sam3_person.detect_boxes_and_masks(frame)
                        _, kb_masks = sam3_kickboard.detect_boxes_and_masks(frame)
                        last_sam3_boxes = _trim_person_boxes_by_kickboard_masks(
                            person_boxes_sam, person_masks, kb_masks
                        )
                    else:
                        last_sam3_boxes = sam3_person.detect(frame)
                    sam3_hold_left = sam3_hold
                elif last_sam3_boxes and sam3_hold_left > 0:
                    sam3_hold_left -= 1
                else:
                    last_sam3_boxes = []

                # 3) 병합: YOLO 박스 + (YOLO와 겹치지 않는 SAM 박스)
                person_boxes = list(yolo_boxes)
                if pose_xy is not None and pose_xy.ndim == 3 and pose_xy.shape[0] > 0:
                    merged_xy = []
                    merged_cf = []
                    for i in range(pose_xy.shape[0]):
                        xy17, cf17 = _to_pose_17(pose_xy[i], pose_conf[i] if pose_conf is not None and i < pose_conf.shape[0] else None)
                        merged_xy.append(xy17)
                        merged_cf.append(cf17)
                else:
                    merged_xy = []
                    merged_cf = []

                for sam_box in last_sam3_boxes:
                    best = max(
                        [_iou_xyxy(sam_box, yb) for yb in yolo_boxes] if yolo_boxes else [0.0],
                        default=0.0,
                    )
                    if best >= merge_iou:
                        continue
                    person_boxes.append(sam_box)
                    sx1, sy1, sx2, sy2 = sam_box
                    crop_xy, crop_cf = _pose_on_crop(
                        pose_model, frame, sx1, sy1, sx2, sy2,
                        pad=30, imgsz=640,
                    )
                    xy17, cf17 = _to_pose_17(crop_xy if crop_xy is not None else np.zeros((NUM_KP, 2), dtype=np.float32), crop_cf)
                    merged_xy.append(xy17)
                    merged_cf.append(cf17)

                if merged_xy:
                    pose_xy = np.stack(merged_xy, axis=0)
                    pose_conf = np.stack(merged_cf, axis=0) if merged_cf else None
                else:
                    pose_xy = np.zeros((0, NUM_KP, 2), dtype=np.float32)
                    pose_conf = np.zeros((0, NUM_KP), dtype=np.float32)

                # 4) ROI 필터 (sam3-person-video 모드에서는 키포인트 필터 완화)
                n_pose = pose_xy.shape[0]
                min_kp_include = max(0, int(args.min_body_kp_to_include))
                kp_conf_include = float(args.min_kp_conf_to_include)
                skip_kp_filter = use_sam3_person_video
                valid_indices: list[int] = []
                for i in range(min(n_pose, len(person_boxes))):
                    x1, y1, x2, y2 = person_boxes[i]
                    cx = (x1 + x2) * 0.5
                    cy = (y1 + y2) * 0.5
                    if ignore_rois and any(point_in_poly(roi, cx, cy) for roi in ignore_rois):
                        continue
                    if skip_kp_filter:
                        valid_indices.append(i)
                        continue
                    in_force = False
                    if force_include_rois:
                        for roi in force_include_rois:
                            if point_in_poly(roi, cx, cy):
                                in_force = True
                                break
                            for px, py in ((x1, y1), (x2, y1), (x2, y2), (x1, y2)):
                                if point_in_poly(roi, px, py):
                                    in_force = True
                                    break
                            if in_force:
                                break
                    if in_force:
                        valid_indices.append(i)
                        continue
                    kp_cf_i = pose_conf[i] if pose_conf is not None and i < pose_conf.shape[0] else None
                    if kp_cf_i is None:
                        continue
                    body_kp = kp_cf_i[5:17] if len(kp_cf_i) >= 17 else kp_cf_i[5:]
                    n_valid_body = sum(1 for c in body_kp if float(c) >= kp_conf_include)
                    if n_valid_body >= min_kp_include:
                        valid_indices.append(i)

                if valid_indices:
                    person_boxes = [person_boxes[i] for i in valid_indices]
                    pose_xy = pose_xy[valid_indices]
                    pose_conf = pose_conf[valid_indices] if pose_conf is not None else None
                else:
                    person_boxes = []
                    pose_xy = np.zeros((0, NUM_KP, 2), dtype=np.float32)
                    pose_conf = np.zeros((0, NUM_KP), dtype=np.float32)

                tids = tracker.update(person_boxes) if person_boxes else []
                if bbox_smoother is not None and person_boxes and tids:
                    person_boxes = bbox_smoother.smooth(person_boxes, tids)
                if person_boxes and pose_xy.shape[0] > 0:
                    pose_xy, pose_conf = _sanitize_keypoints(pose_xy, pose_conf, person_boxes)
                if kp_smoother is not None and person_boxes and tids and pose_xy.shape[0] > 0:
                    pose_xy, pose_conf = kp_smoother.smooth(pose_xy, pose_conf, person_boxes, tids)

                if bbox_log_accum is not None:
                    dets = []
                    for i in range(min(len(person_boxes), pose_xy.shape[0])):
                        x1, y1, x2, y2 = person_boxes[i]
                        kp_xy = pose_xy[i]
                        kp_cf = pose_conf[i] if pose_conf is not None and i < pose_conf.shape[0] else None
                        tid = int(tids[i]) if i < len(tids) else i
                        kp_list = [[float(kp_xy[j, 0]), float(kp_xy[j, 1])] for j in range(min(NUM_KP, kp_xy.shape[0]))]
                        cf_list = [float(kp_cf[j]) for j in range(NUM_KP)] if kp_cf is not None and len(kp_cf) >= NUM_KP else [0.0] * NUM_KP
                        dets.append({"box": [x1, y1, x2, y2], "track_id": tid, "keypoints": kp_list, "kp_conf": cf_list})
                    bbox_log_accum.append({"frame_idx": frame_idx, "detections": dets})

            pose_infos = []
            for i in range(min(len(person_boxes), pose_xy.shape[0], len(tids))):
                x1, y1, x2, y2 = person_boxes[i]
                tid = int(tids[i]) if i < len(tids) else i
                tb = BBox(x=int(x1), y=int(y1), width=int(x2 - x1), height=int(y2 - y1))
                kp_xy = pose_xy[i]
                kp_cf = pose_conf[i] if pose_conf is not None and i < pose_conf.shape[0] else None
                kps = []
                for j in range(17):
                    x = float(kp_xy[j, 0]) if j < kp_xy.shape[0] else 0.0
                    y = float(kp_xy[j, 1]) if j < kp_xy.shape[0] else 0.0
                    c = float(kp_cf[j]) if kp_cf is not None and j < len(kp_cf) else 0.0
                    kps.append(KeyPoint(x=x, y=y, confidence=c))
                pose_infos.append(
                    PoseTrackingInfo(
                        track_id=tid, class_id=0, score=1.0, track_bbox=tb, is_detected=True,
                        pose_bbox=tb, keypoints=kps,
                        keypoint_overall_confidence=float(np.mean(kp_cf)) if kp_cf is not None else 0.0,
                        pose_matched=True, person_id=i,
                    )
                )

            events = processor.process_channel_events(
                channel_id=channel_id, pose_detections=pose_infos,
                frame_count=int(frame_idx), timestamp=float(t_sec), frame_width=W, frame_height=H,
            )
            alarm_active = False
            st = processor.channel_states.get(channel_id)
            if st is not None:
                for window in st.track_windows.values():
                    if len(window) >= processor.min_detection_frames and sum(window) >= processor.min_detection_frames:
                        alarm_active = True
                        break
            if alarm_active:
                last_alarm_t = t_sec
            alarm_on = (t_sec - last_alarm_t) <= float(args.alarm_hold_seconds) and last_alarm_t > -1e8

            if not args.no_video and writer is not None:
                viz = frame.copy()
                if getattr(args, "red_overlay_on_alarm", True) and alarm_on:
                    alpha = max(0.0, min(1.0, float(getattr(args, "red_overlay_alpha", 0.35))))
                    red_layer = np.zeros_like(viz)
                    red_layer[:] = (0, 0, 255)
                    viz = cv2.addWeighted(red_layer, alpha, viz, 1.0 - alpha, 0)
                if args.draw_boxes:
                    for (x1, y1, x2, y2) in person_boxes:
                        col = (0, 0, 255) if alarm_on else (0, 255, 0)
                        cv2.rectangle(viz, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                        if getattr(args, "bbox_label_coords", False):
                            label = f"{int(x1)},{int(y1)},{int(x2)},{int(y2)}"
                            (tw, th), _ = cv2.getTextSize(
                                label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
                            )
                            tx, ty = int(x1), max(th + 4, int(y1) - 4)
                            cv2.rectangle(
                                viz, (tx, ty - th - 2), (tx + tw + 4, ty + 2), (0, 0, 0), -1
                            )
                            cv2.putText(
                                viz, label, (tx + 2, ty - 2),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                            )
                kp_thr = float(args.skeleton_kp_conf)
                line_w = max(1, int(getattr(args, "skeleton_line_width", 1)))
                circle_r = max(1, int(getattr(args, "skeleton_circle_radius", 3)))
                for idx in range(pose_xy.shape[0]):
                    kp_xy = pose_xy[idx]
                    kp_cf = pose_conf[idx] if pose_conf is not None and idx < pose_conf.shape[0] else None
                    bbox = person_boxes[idx] if idx < len(person_boxes) else None
                    _draw_pose_skeleton(viz, kp_xy, kp_cf, kp_thr=kp_thr, person_bbox=bbox, line_thickness=line_w, circle_radius=circle_r)
                status_txt = "FALLDOWN DETECTED" if alarm_on else "SAFE"
                viz = draw_status_card(viz, title="FALLDOWN STATUS", rows=[("Status:", status_txt)], status_txt=status_txt)
                icon = (alarm_gif if alarm_on else safe_gif).render(t_seconds=t_sec, size=args.gif_size)
                overlay_bgra(viz, icon, 15, H - args.gif_size - 15)
                writer.write(viz)
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if bbox_log_accum is not None and bbox_log_path:
        log_path = Path(maybe_remap_path(bbox_log_path))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"fps": fps, "width": W, "height": H, "frames": bbox_log_accum}
        log_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[bbox-log] Saved {len(bbox_log_accum)} frames to {log_path}")

    if out_path and out_path.exists():
        print(f"[OK] Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
