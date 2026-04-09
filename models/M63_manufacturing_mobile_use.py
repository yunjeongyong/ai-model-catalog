#!/usr/bin/env python3
"""
작업 중 휴대폰 사용 감지 (Pose + SAM3 휴대폰 검출).

- 사람 + 키포인트: YOLO Pose (yolo11s-pose 등)
- 휴대폰 검출: SAM3 텍스트 프롬프트 ("cell phone" / "mobile phone")
- "사용 중": 휴대폰 bbox가 손/얼굴 키포인트 근처에 있을 때
- 기존 YOLO 휴대폰 검출: run_pose_phone_use_indicator.py

Usage:
  python run_pose_phone_use_indicator_sam3.py --video /path/to/video.mp4
  python run_pose_phone_use_indicator_sam3.py --video /path/to/video.mp4 --sam3-lib /workspace/third_party/sam3 --sam3-every 3
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import GifIndicator, draw_status_card, maybe_remap_path, overlay_bgra  # noqa: E402

DEFAULT_POSE_WEIGHTS = "/workspace/yolo11s-pose.pt"
DEFAULT_VIDEO = "/workspace/video/fac_video2.mp4"
DEFAULT_SAFE_GIF = "/workspace/video/animation/Green Security Camera.gif"
DEFAULT_ALARM_GIF = "/workspace/video/animation/Alert.gif"

# SAM3 휴대폰 프롬프트 (영문)
SAM3_PHONE_PROMPT = "cell phone"

PHONE_USE_KEYPOINT_IDS = (0, 1, 2, 9, 10)  # nose, eyes, wrists

SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]
_COCO17_EDGES: list[tuple[int, int]] = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (3, 5), (4, 6), (5, 6), (5, 11), (6, 12), (11, 12),
    (5, 7), (7, 9), (6, 8), (8, 10),
    (11, 13), (13, 15), (12, 14), (14, 16),
]
_HEAD_KP_IDS = {0, 1, 2, 3, 4}
_UPPER_KP_IDS = {5, 6, 7, 8, 9, 10}
_LOWER_KP_IDS = {11, 12, 13, 14, 15, 16}
_COLOR_LINE, _COLOR_HEAD = (0, 255, 255), (255, 0, 0)
_COLOR_UPPER, _COLOR_LOWER = (0, 255, 0), (0, 0, 255)


def _as_numpy(x):
    if x is None:
        return None
    try:
        return x.cpu().numpy()
    except Exception:
        pass
    try:
        return np.asarray(x)
    except Exception:
        return None


def _extract_pose_keypoints(result):
    kp = getattr(result, "keypoints", None)
    if kp is None:
        return None, None
    xy = _as_numpy(getattr(kp, "xy", None))
    cf = _as_numpy(getattr(kp, "conf", None))
    if xy is not None and xy.ndim == 3 and xy.shape[-1] >= 2:
        return xy.astype(np.float32), (cf.astype(np.float32) if cf is not None else None)
    data = _as_numpy(getattr(kp, "data", None))
    if data is not None and data.ndim == 3 and data.shape[-1] >= 2:
        xy2 = data[:, :, :2].astype(np.float32)
        cf2 = data[:, :, 2].astype(np.float32) if data.shape[-1] >= 3 else None
        return xy2, cf2
    return None, None


def _phone_near_pose_keypoints(
    kp_xy: np.ndarray,
    kp_conf: np.ndarray | None,
    phone_boxes: list[tuple[float, float, float, float]],
    *,
    kp_ids: tuple[int, ...] = PHONE_USE_KEYPOINT_IDS,
    kp_conf_thresh: float = 0.25,
    dist_thresh_px: float = 80.0,
    expand_phone_px: float = 20.0,
) -> bool:
    if kp_xy is None or kp_xy.size == 0 or not phone_boxes:
        return False
    K = kp_xy.shape[0]
    for kid in kp_ids:
        if kid >= K:
            continue
        if kp_conf is not None and kid < kp_conf.shape[0] and kp_conf[kid] < kp_conf_thresh:
            continue
        kx, ky = float(kp_xy[kid, 0]), float(kp_xy[kid, 1])
        for pb in phone_boxes:
            px1, py1, px2, py2 = pb
            px1 -= expand_phone_px
            py1 -= expand_phone_px
            px2 += expand_phone_px
            py2 += expand_phone_px
            if px1 <= kx <= px2 and py1 <= ky <= py2:
                return True
            cx = 0.5 * (pb[0] + pb[2])
            cy = 0.5 * (pb[1] + pb[3])
            dist = np.hypot(kx - cx, ky - cy)
            if dist <= dist_thresh_px:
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
    aa = (ax2 - ax1) * (ay2 - ay1)
    bb = (bx2 - bx1) * (by2 - by1)
    denom = aa + bb - inter
    return float(inter / denom) if denom > 1e-6 else 0.0


def _smooth_phone_boxes(
    prev_boxes: list[tuple[float, float, float, float]],
    curr_boxes: list[tuple[float, float, float, float]],
    alpha: float = 0.5,
    iou_thr: float = 0.2,
) -> list[tuple[float, float, float, float]]:
    if not curr_boxes:
        return []
    if not prev_boxes or alpha >= 1.0 or alpha <= 0.0:
        return list(curr_boxes)
    used_prev: set[int] = set()
    result: list[tuple[float, float, float, float]] = []
    for c in curr_boxes:
        best_iou, best_j, best_p = -1.0, -1, None
        for j, p in enumerate(prev_boxes):
            if j in used_prev:
                continue
            iou = _iou_xyxy(p, c)
            if iou > best_iou:
                best_iou, best_j, best_p = iou, j, p
        if best_p is not None and best_iou >= iou_thr:
            used_prev.add(best_j)
            p = best_p
            cx_n = (c[0] + c[2]) * 0.5
            cy_n = (c[1] + c[3]) * 0.5
            w_n = c[2] - c[0]
            h_n = c[3] - c[1]
            cx_p = (p[0] + p[2]) * 0.5
            cy_p = (p[1] + p[3]) * 0.5
            w_p = p[2] - p[0]
            h_p = p[3] - p[1]
            cx = alpha * cx_n + (1.0 - alpha) * cx_p
            cy = alpha * cy_n + (1.0 - alpha) * cy_p
            w = alpha * w_n + (1.0 - alpha) * w_p
            h = alpha * h_n + (1.0 - alpha) * h_p
            result.append((cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5))
        else:
            result.append(c)
    return result


def _kp_color(kp_id: int) -> tuple[int, int, int]:
    if kp_id in _HEAD_KP_IDS:
        return _COLOR_HEAD
    if kp_id in _UPPER_KP_IDS:
        return _COLOR_UPPER
    if kp_id in _LOWER_KP_IDS:
        return _COLOR_LOWER
    return _COLOR_UPPER


def _draw_pose_skeleton_rtmpose_style(
    bgr: np.ndarray,
    kp_xy: np.ndarray,
    kp_conf: np.ndarray | None,
    *,
    kp_thr: float = 0.1,
    min_valid_kps: int = 3,
    person_bbox: tuple[float, float, float, float] | None = None,
) -> None:
    if kp_xy is None or kp_xy.ndim < 2:
        return
    K = min(17, kp_xy.shape[0])
    cf = np.full(K, 0.5, dtype=np.float32)
    if kp_conf is not None and kp_conf.size > 0:
        n = min(K, kp_conf.size)
        cf[:n] = np.asarray(kp_conf).flat[:n].astype(np.float32)
    n_valid = sum(1 for i in range(K) if cf[i] >= kp_thr)
    if n_valid < min_valid_kps:
        return
    h, w = bgr.shape[:2]
    xy = kp_xy[:K].astype(np.float64)
    if person_bbox is not None and len(person_bbox) >= 4:
        bx1, by1, bx2, by2 = person_bbox

        def _inside(i: int) -> bool:
            return bx1 <= xy[i, 0] <= bx2 and by1 <= xy[i, 1] <= by2

        for (a, b) in _COCO17_EDGES:
            if a >= K or b >= K or cf[a] < kp_thr or cf[b] < kp_thr:
                continue
            if not (_inside(a) and _inside(b)):
                continue
            x1_ = int(round(xy[a, 0]))
            y1_ = int(round(xy[a, 1]))
            x2_ = int(round(xy[b, 0]))
            y2_ = int(round(xy[b, 1]))
            cv2.line(bgr, (x1_, y1_), (x2_, y2_), _COLOR_LINE, 2, cv2.LINE_AA)
        for i in range(K):
            if cf[i] < kp_thr or not _inside(i):
                continue
            xi = int(round(xy[i, 0]))
            yi = int(round(xy[i, 1]))
            cv2.circle(bgr, (xi, yi), 4, _kp_color(i), -1, cv2.LINE_AA)
    else:
        for (a, b) in _COCO17_EDGES:
            if a >= K or b >= K or cf[a] < kp_thr or cf[b] < kp_thr:
                continue
            x1_ = int(round(np.clip(xy[a, 0], 0, w - 1)))
            y1_ = int(round(np.clip(xy[a, 1], 0, h - 1)))
            x2_ = int(round(np.clip(xy[b, 0], 0, w - 1)))
            y2_ = int(round(np.clip(xy[b, 1], 0, h - 1)))
            cv2.line(bgr, (x1_, y1_), (x2_, y2_), _COLOR_LINE, 2, cv2.LINE_AA)
        for i in range(K):
            if cf[i] < kp_thr:
                continue
            xi = int(round(np.clip(xy[i, 0], 0, w - 1)))
            yi = int(round(np.clip(xy[i, 1], 0, h - 1)))
            cv2.circle(bgr, (xi, yi), 4, _kp_color(i), -1, cv2.LINE_AA)


def _import_yolo():
    try:
        from ultralytics import YOLO
        return YOLO
    except Exception:
        sys.path.insert(0, "/workspace/XIITotalEngine/model_manager/3rdparty/ultralytics")
        from ultralytics import YOLO
        return YOLO


# ---------------------------------------------------------------------------
# SAM3 휴대폰 검출
# ---------------------------------------------------------------------------

class Sam3PhoneDetector:
    def __init__(self, checkpoint_path: str | None, sam3_lib_path: str, conf_th: float = 0.3, prompt: str = "cell phone"):
        sys.path.insert(0, sam3_lib_path)
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        print("[SAM3] Loading model (phone detection)...")
        t0 = time.time()
        self._model = build_sam3_image_model(
            checkpoint_path=checkpoint_path or None,
            load_from_HF=(not (checkpoint_path and str(checkpoint_path).strip())),
        )
        self._processor = Sam3Processor(self._model)
        self.conf_th = conf_th
        self._prompts = {"phone": (prompt or "cell phone").strip()}
        print(f"[SAM3] Model loaded in {time.time()-t0:.1f}s")

    def detect(self, frame_bgr: np.ndarray) -> list[tuple[float, float, float, float]]:
        from PIL import Image

        pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        state = self._processor.set_image(pil)
        phone_boxes: list[tuple[float, float, float, float]] = []
        try:
            out = self._processor.set_text_prompt(state=state, prompt=self._prompts["phone"])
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
                phone_boxes.append((float(x1), float(y1), float(x2), float(y2)))
        except Exception:
            pass
        return phone_boxes


def main() -> int:
    ap = argparse.ArgumentParser(description="휴대폰 사용 감지 (Pose + SAM3 휴대폰 검출)")
    ap.add_argument("--pose-weights", type=str, default=DEFAULT_POSE_WEIGHTS, help="YOLO Pose 모델")
    ap.add_argument("--video", type=str, default=DEFAULT_VIDEO)
    ap.add_argument("--output-dir", type=str, default="")
    ap.add_argument("--safe-gif", type=str, default=DEFAULT_SAFE_GIF)
    ap.add_argument("--alarm-gif", type=str, default=DEFAULT_ALARM_GIF)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--pose-conf", type=float, default=0.35, help="Pose person 검출 신뢰도")
    ap.add_argument("--kp-conf", type=float, default=0.25, help="키포인트 신뢰도 (손/얼굴)")
    ap.add_argument("--dist-thresh", type=float, default=80.0, help="휴대폰–키포인트 거리 임계(px)")
    ap.add_argument("--gif-size", type=int, default=144)
    ap.add_argument("--gif-fps", type=float, default=25.0)
    ap.add_argument("--alarm-hold-seconds", type=float, default=3.0)
    ap.add_argument("--alarm-hold-until-end", action="store_true", help="한 번 알람 울리면 영상 끝까지 유지(임시 옵션)")
    ap.add_argument("--draw-skeleton", action="store_true", default=True)
    ap.add_argument("--no-draw-skeleton", action="store_false", dest="draw_skeleton")
    ap.add_argument("--red-overlay-on-alarm", action="store_true", default=True, dest="red_overlay_on_alarm")
    ap.add_argument("--no-red-overlay-on-alarm", action="store_false", dest="red_overlay_on_alarm")
    ap.add_argument("--red-overlay-alpha", type=float, default=0.35)
    ap.add_argument("--phone-smooth-alpha", type=float, default=0.0, help="0=스무딩 없음(bbox 지연 감소). 0.5 등이면 이전 박스와 blending")
    ap.add_argument("--phone-hold-frames", type=int, default=2)

    ap.add_argument("--sam3-lib", default="/workspace/third_party/sam3", help="SAM3 패키지 루트")
    ap.add_argument("--sam3-ckpt", default="", help="SAM3 체크포인트. 비우면 HF 자동 다운로드")
    ap.add_argument("--sam3-conf", type=float, default=0.3, help="SAM3 휴대폰 검출 신뢰도")
    ap.add_argument("--sam3-every", type=int, default=2, help="SAM3 실행 간격 (프레임). 1=매 프레임. 클수록 bbox 지연 커짐")
    ap.add_argument("--sam3-prompt", type=str, default=SAM3_PHONE_PROMPT, help="SAM3 휴대폰 텍스트 프롬프트")
    args = ap.parse_args()

    video = Path(maybe_remap_path(args.video))
    if not video.exists():
        raise FileNotFoundError(video)

    out_dir = Path(maybe_remap_path(args.output_dir)) if args.output_dir else Path("/workspace/output_jskim") / f"pose_phone_use_sam3_{video.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "output_video.mp4"

    sam3_lib = Path(args.sam3_lib)
    ckpt_raw = (getattr(args, "sam3_ckpt", "") or "").strip()
    if ckpt_raw:
        checkpoint_path = ckpt_raw
    else:
        for candidate in [
            sam3_lib / "sam3.pt",
            sam3_lib / "checkpoints" / "sam3.pt",
            Path("/workspace/sam3/sam3.pt"),
        ]:
            if candidate.is_file():
                checkpoint_path = str(candidate)
                print(f"[SAM3] Using local checkpoint: {checkpoint_path}")
                break
        else:
            checkpoint_path = None

    YOLO = _import_yolo()
    pose_model = YOLO(args.pose_weights)
    phone_detector = Sam3PhoneDetector(
        checkpoint_path=checkpoint_path,
        sam3_lib_path=str(sam3_lib),
        conf_th=args.sam3_conf,
        prompt=getattr(args, "sam3_prompt", SAM3_PHONE_PROMPT) or "cell phone",
    )

    safe_gif = GifIndicator(args.safe_gif, fps=float(args.gif_fps))
    alarm_gif = GifIndicator(args.alarm_gif, fps=float(args.gif_fps))

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    last_alarm_t = -1e9
    frame_idx = 0
    alarm_ever_triggered = False
    prev_phone_boxes: list[tuple[float, float, float, float]] = []
    phone_hold_remaining: int = 0
    last_sam3_phone_boxes: list[tuple[float, float, float, float]] = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            t_sec = frame_idx / max(fps, 1e-6)

            # 1) Pose
            pose_res = pose_model.predict(source=frame, imgsz=args.imgsz, conf=args.pose_conf, verbose=False)
            pose_xy, pose_conf = None, None
            person_boxes_from_pose: list[tuple[float, float, float, float]] = []
            if pose_res and pose_res[0].boxes is not None:
                boxes = pose_res[0].boxes
                xyxy = _as_numpy(boxes.xyxy)
                if xyxy is not None and xyxy.ndim == 2:
                    for i in range(len(xyxy)):
                        person_boxes_from_pose.append((float(xyxy[i, 0]), float(xyxy[i, 1]), float(xyxy[i, 2]), float(xyxy[i, 3])))
                pose_xy, pose_conf = _extract_pose_keypoints(pose_res[0])
            if pose_xy is not None:
                pose_xy = np.squeeze(pose_xy)
                if pose_conf is not None:
                    pose_conf = np.squeeze(pose_conf)
                if pose_xy.ndim == 2:
                    pose_xy = pose_xy[np.newaxis, ...]
                    if pose_conf is not None:
                        pose_conf = pose_conf[np.newaxis, ...]

            # 2) Phone detection (SAM3, every N frames)
            if frame_idx % args.sam3_every == 0:
                last_sam3_phone_boxes = phone_detector.detect(frame)
            phone_boxes = list(last_sam3_phone_boxes)

            if getattr(args, "phone_smooth_alpha", 0.5) > 0:
                phone_boxes = _smooth_phone_boxes(
                    prev_phone_boxes,
                    phone_boxes,
                    alpha=float(args.phone_smooth_alpha),
                    iou_thr=0.2,
                )
            hold_frames = max(0, int(getattr(args, "phone_hold_frames", 2)))
            if phone_boxes:
                prev_phone_boxes = phone_boxes
                phone_hold_remaining = hold_frames
            elif prev_phone_boxes and phone_hold_remaining > 0 and hold_frames > 0:
                phone_boxes = list(prev_phone_boxes)
                phone_hold_remaining -= 1
            else:
                phone_hold_remaining = 0

            # 3) Phone use
            phone_use_count = 0
            n_pose = pose_xy.shape[0] if pose_xy is not None and pose_xy.ndim == 3 else 0
            for idx in range(n_pose):
                kp_xy = pose_xy[idx]
                kp_cf = pose_conf[idx] if pose_conf is not None and idx < pose_conf.shape[0] else None
                if _phone_near_pose_keypoints(
                    kp_xy,
                    kp_cf,
                    phone_boxes,
                    kp_conf_thresh=args.kp_conf,
                    dist_thresh_px=args.dist_thresh,
                ):
                    phone_use_count += 1

            alarm_on = phone_use_count > 0
            if alarm_on:
                last_alarm_t = t_sec
                alarm_ever_triggered = True
            if getattr(args, "alarm_hold_until_end", False) and alarm_ever_triggered:
                alarm_on = True
            elif (t_sec - last_alarm_t) <= args.alarm_hold_seconds and last_alarm_t > -1e8:
                alarm_on = True

            viz = frame.copy()
            if getattr(args, "red_overlay_on_alarm", True) and alarm_on:
                alpha = max(0.0, min(1.0, float(getattr(args, "red_overlay_alpha", 0.35))))
                red_layer = np.zeros_like(viz)
                red_layer[:] = (0, 0, 255)
                viz = cv2.addWeighted(red_layer, alpha, viz, 1.0 - alpha, 0)
            if pose_xy is not None and pose_xy.ndim == 3:
                for idx in range(pose_xy.shape[0]):
                    kp_xy = pose_xy[idx]
                    kp_cf = pose_conf[idx] if pose_conf is not None and idx < pose_conf.shape[0] else None
                    if idx < len(person_boxes_from_pose):
                        x1, y1, x2, y2 = person_boxes_from_pose[idx]
                        col = (0, 0, 255) if alarm_on else (0, 255, 0)
                        cv2.rectangle(viz, (int(x1), int(y1)), (int(x2), int(y2)), col, 2)
                    if args.draw_skeleton:
                        person_bbox = person_boxes_from_pose[idx] if idx < len(person_boxes_from_pose) else None
                        _draw_pose_skeleton_rtmpose_style(
                            viz, kp_xy, kp_cf,
                            kp_thr=args.kp_conf,
                            min_valid_kps=3,
                            person_bbox=person_bbox,
                        )
            for (x1, y1, x2, y2) in phone_boxes:
                cv2.rectangle(viz, (int(x1), int(y1)), (int(x2), int(y2)), (255, 165, 0), 3)
                cv2.putText(viz, "cell phone", (int(x1), int(y1) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 165, 0), 1, cv2.LINE_AA)

            status_txt = "PHONE USE DETECTED" if alarm_on else "SAFE"
            viz = draw_status_card(
                viz,
                title="PHONE USE",
                rows=[
                    ("Persons:", str(n_pose)),
                    ("Phone use:", str(phone_use_count)),
                    ("Status:", status_txt),
                ],
                status_txt=status_txt,
            )
            icon = (alarm_gif if alarm_on else safe_gif).render(t_seconds=t_sec, size=args.gif_size)
            overlay_bgra(viz, icon, 15, H - args.gif_size - 15)
            writer.write(viz)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    print(f"[OK] Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
