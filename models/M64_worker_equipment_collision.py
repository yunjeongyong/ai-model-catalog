#!/usr/bin/env python3
"""
작업자–설비 충돌 감지 (Gradio 폴리곤 ROI → SAM3 추적 + YOLO 사람).

- **ROI**: 사용자가 Gradio UI에서 첫 프레임 위에 그린 폴리곤 = 추적할 설비의 형태.
- **추적**: SAM3 text grounding → ROI 겹침 필터 → 프레임별 seg mask 캐시.
  SAM3 감지 실패 시 ROI 폴리곤을 정적 seg mask로 사용.
- **충돌**: 사람(YOLO) bbox 영역이 설비 세그멘테이션 마스크와 겹치면 알람.
- 결과: 설비 seg mask + contour, 사람 bbox(초록/빨강), 알람 시 빨간 오버레이 + GIF.

**트래커** (--tracker): sam3(기본) / polygon(ROI 고정).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (
    GifIndicator,
    draw_status_card,
    load_polygon_scaled,
    maybe_remap_path,
    overlay_bgra,
    point_in_poly,
)

DEFAULT_VIDEO = "/workspace/078.스마트_제조_시설_안전_감시를_위한_데이터/human-accident-all/bump/human-accident_bump_rgb_1125_cctv2.mp4"
DEFAULT_ROI_JSON = "/workspace/output_jskim/groundingdino_roi/e2e_20260311_141018/roi_e2e.json"
DEFAULT_PERSON_WEIGHTS = "/workspace/models/yolov12l.pt"
DEFAULT_SAFE_GIF = "/workspace/video/animation/Green Security Camera.gif"
DEFAULT_ALARM_GIF = "/workspace/video/animation/Alert.gif"


# ---------------------------------------------------------------------------
# YOLO import
# ---------------------------------------------------------------------------

def _import_yolo():
    try:
        from ultralytics import YOLO
        return YOLO
    except Exception:
        sys.path.insert(0, "/workspace/XIITotalEngine/model_manager/3rdparty/ultralytics")
        from ultralytics import YOLO
        return YOLO


# ---------------------------------------------------------------------------
# 폴리곤 → bbox / mask 유틸
# ---------------------------------------------------------------------------

def load_polygon_from_json(json_path: str, video_w: int, video_h: int) -> np.ndarray:
    """ROI JSON에서 폴리곤 좌표를 읽고, 영상 해상도에 맞게 스케일링.

    Returns:
        np.ndarray, shape (N, 2), dtype int32
    """
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))

    polygons = data.get("polygons", [])
    if polygons and polygons[0].get("points"):
        pts = polygons[0]["points"]
    else:
        pts = data.get("points_used", [])

    if not pts or len(pts) < 3:
        raise ValueError(f"폴리곤 좌표가 부족합니다 (3점 이상 필요): {json_path}")

    json_w, json_h = data.get("image_size", [video_w, video_h])
    scale_x = video_w / json_w
    scale_y = video_h / json_h

    scaled = [[int(x * scale_x), int(y * scale_y)] for x, y in pts]
    return np.array(scaled, dtype=np.int32)


def polygon_to_mask(roi_contour: np.ndarray, H: int, W: int) -> np.ndarray:
    """폴리곤 좌표(N,2)를 (H,W) boolean 마스크로 변환."""
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mask, [roi_contour], 1)
    return mask.astype(bool)


# ---------------------------------------------------------------------------
# 트래커: ROI 폴리곤 정적 마스크 (fallback / 기본)
# ---------------------------------------------------------------------------

class _EquipmentTrackerPolygon:
    """ROI 폴리곤을 정적 세그멘테이션 마스크로 매 프레임 반환."""

    def __init__(
        self,
        roi_contour: np.ndarray,
        initial_bbox: Tuple[float, float, float, float],
        W: int,
        H: int,
    ):
        self._bbox = initial_bbox
        self.last_mask: np.ndarray = polygon_to_mask(roi_contour, H, W)

    def update(self, frame: np.ndarray, frame_idx: int) -> Tuple[Tuple[float, float, float, float], bool]:
        return self._bbox, True


# ---------------------------------------------------------------------------
# 트래커: SAM3 text grounding → ROI 겹침 필터
# ---------------------------------------------------------------------------

class _EquipmentTrackerSam3:
    """SAM3 text grounding 결과 중 ROI 영역과 겹치는 마스크만 캐시."""

    def __init__(
        self,
        cached_masks: List[np.ndarray],
        initial_bbox: Tuple[float, float, float, float],
    ):
        self._cached_masks = cached_masks
        self._bbox = initial_bbox
        self.last_mask: Optional[np.ndarray] = cached_masks[0] if cached_masks else None

    def update(self, frame: np.ndarray, frame_idx: int) -> Tuple[Tuple[float, float, float, float], bool]:
        if frame_idx < len(self._cached_masks):
            self.last_mask = self._cached_masks[frame_idx]
        if self.last_mask is not None:
            ys, xs = np.where(self.last_mask)
            if len(xs):
                self._bbox = (float(xs.min()), float(ys.min()),
                              float(xs.max()), float(ys.max()))
        return self._bbox, True


def _polygon_to_click_points(
    roi_contour: np.ndarray,
    n_points: int = 6,
) -> List[List[int]]:
    """ROI 폴리곤의 내부 중심선을 따라 n_points개의 클릭 포인트 생성."""
    xs = roi_contour[:, 0]
    ys = roi_contour[:, 1]
    y_min, y_max = int(ys.min()), int(ys.max())
    y_span = y_max - y_min
    if y_span < 1:
        cx = int(xs.mean())
        return [[cx, y_min]]

    points = []
    for i in range(n_points):
        t = (i + 0.5) / n_points
        y = int(y_min + t * y_span)
        row_xs = xs[np.abs(ys - y) < max(y_span * 0.1, 10)]
        cx = int(row_xs.mean()) if len(row_xs) else int(xs.mean())
        points.append([cx, y])
    return points


def _try_sam3_tracker(
    video_path: Path,
    initial_bbox: Tuple[float, float, float, float],
    roi_contour: np.ndarray,
    W: int,
    H: int,
    num_frames: int,
    text_prompt: str,
    sam3_lib: str | None = None,
    sam3_ckpt: str | None = None,
) -> _EquipmentTrackerSam3 | None:
    """SAM3 2단계 세그멘테이션 트래킹:
    1) text prompt → propagate (캐시 구축)
    2) ROI 폴리곤에서 point prompt 추가 → re-propagate (해당 객체 세그멘테이션)
    """
    sam3_root = Path(maybe_remap_path(sam3_lib or "/workspace/third_party/sam3"))
    if not sam3_root.exists():
        return None
    if str(sam3_root) not in sys.path:
        sys.path.insert(0, str(sam3_root))

    checkpoint_path = None
    if sam3_ckpt and str(sam3_ckpt).strip():
        checkpoint_path = maybe_remap_path(sam3_ckpt)
    else:
        for candidate in [
            sam3_root / "sam3.pt",
            sam3_root / "checkpoints" / "sam3.pt",
            Path("/workspace/sam3/sam3.pt"),
        ]:
            if Path(candidate).is_file():
                checkpoint_path = str(candidate)
                break

    try:
        from sam3.model.sam3_video_predictor import Sam3VideoPredictor
    except ImportError:
        return None

    POINT_OBJ_ID = 200

    try:
        print(f"[SAM3] Loading video model...")
        predictor = Sam3VideoPredictor(checkpoint_path=checkpoint_path)
        res = predictor.handle_request({
            "type": "start_session",
            "resource_path": str(video_path),
        })
        session_id = res["session_id"]

        # --- Step 1: text prompt → propagate (캐시 구축) ---
        print(f"[SAM3] Step 1: text prompt '{text_prompt}' → propagate...")
        predictor.handle_request({
            "type": "add_prompt",
            "session_id": session_id,
            "frame_index": 0,
            "text": text_prompt,
        })
        for _ in predictor.handle_stream_request({
            "type": "propagate_in_video",
            "session_id": session_id,
        }):
            pass
        print("[SAM3] Step 1 done (cache populated).")

        # --- Step 2: point prompt on ROI polygon → re-propagate ---
        click_pts = _polygon_to_click_points(roi_contour, n_points=6)
        points_rel = torch.tensor(
            [[x / W, y / H] for x, y in click_pts], dtype=torch.float32,
        )
        labels = torch.ones(len(click_pts), dtype=torch.int32)

        print(f"[SAM3] Step 2: point prompt ({len(click_pts)} points) → propagate...")
        predictor.handle_request({
            "type": "add_prompt",
            "session_id": session_id,
            "frame_index": 0,
            "points": points_rel,
            "point_labels": labels,
            "obj_id": POINT_OBJ_ID,
        })

        n = max(num_frames, 1)
        cached_masks: List[Optional[np.ndarray]] = [None] * n
        frames_with_mask = 0

        for r in predictor.handle_stream_request({
            "type": "propagate_in_video",
            "session_id": session_id,
        }):
            fid = r["frame_index"]
            out = r.get("outputs") or {}
            mask_data = out.get("out_binary_masks")
            obj_ids = out.get("out_obj_ids")

            if mask_data is None or not hasattr(mask_data, "shape") or mask_data.shape[0] == 0:
                continue

            # point prompt obj_id의 마스크만 추출
            for i in range(mask_data.shape[0]):
                if obj_ids is not None and int(obj_ids[i]) != POINT_OBJ_ID:
                    continue
                m = mask_data[i]
                if m.ndim == 3:
                    m = m.squeeze(0)
                m_bool = m > 0
                if m_bool.any() and fid < n:
                    cached_masks[fid] = m_bool
                    frames_with_mask += 1

        predictor.handle_request({"type": "close_session", "session_id": session_id})

        if frames_with_mask == 0:
            print("[SAM3] point prompt 마스크를 얻지 못했습니다.")
            return None

        # None 프레임 → forward fill
        last_valid = None
        for i in range(n):
            if cached_masks[i] is not None:
                last_valid = cached_masks[i]
            elif last_valid is not None:
                cached_masks[i] = last_valid

        print(f"[SAM3] Tracking done: {n} frames, {frames_with_mask} with direct mask.")
        return _EquipmentTrackerSam3(cached_masks, initial_bbox)

    except Exception as e:
        print(f"[WARN] SAM3 초기화 실패: {e}")
        import traceback
        traceback.print_exc()
        return None


def _create_equipment_tracker(
    tracker_kind: str,
    initial_bbox: Tuple[float, float, float, float],
    roi_contour: np.ndarray,
    W: int,
    H: int,
    video_path: Path | None = None,
    num_frames: int = 0,
    text_prompt: str = "",
    sam3_lib: str | None = None,
    sam3_ckpt: str | None = None,
):
    """트래커 생성: sam3(기본) → 실패 시 polygon(ROI 고정 마스크)."""
    kind = (tracker_kind or "sam3").strip().lower()
    if kind == "sam3" and video_path is not None and num_frames > 0 and text_prompt:
        sam3_tracker = _try_sam3_tracker(
            video_path, initial_bbox, roi_contour, W, H, num_frames,
            text_prompt=text_prompt,
            sam3_lib=sam3_lib, sam3_ckpt=sam3_ckpt,
        )
        if sam3_tracker is not None:
            return sam3_tracker
        print("[WARN] SAM3 사용 불가 → ROI 폴리곤 마스크로 대체합니다.")
    return _EquipmentTrackerPolygon(roi_contour, initial_bbox, W, H)


# ---------------------------------------------------------------------------
# 충돌 판정
# ---------------------------------------------------------------------------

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
    aa = (ax2 - ax1) * (ay2 - ay1)
    bb = (bx2 - bx1) * (by2 - by1)
    return float(inter / (aa + bb - inter))


def _box_expand(x1: float, y1: float, x2: float, y2: float, margin: float):
    return (x1 - margin, y1 - margin, x2 + margin, y2 + margin)


def _min_distance_xyxy(
    a: Tuple[float, float, float, float],
    b: Tuple[float, float, float, float],
) -> float:
    """두 xyxy bbox 사이의 최소 거리(픽셀). 겹치면 0."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    dx = max(0.0, max(ax1 - bx2, bx1 - ax2))
    dy = max(0.0, max(ay1 - by2, by1 - ay2))
    return (dx * dx + dy * dy) ** 0.5


def _has_mask_collision(
    person_boxes: List[Tuple[float, float, float, float]],
    equipment_mask: np.ndarray | None,
    margin_px: float = 20.0,
) -> bool:
    """사람 bbox(margin 확장) 영역 안에 설비 마스크 픽셀이 1개라도 있으면 충돌."""
    if equipment_mask is None or not person_boxes:
        return False
    H, W = equipment_mask.shape[:2]
    for (px1, py1, px2, py2) in person_boxes:
        y1 = max(0, int(py1 - margin_px))
        y2 = min(H, int(py2 + margin_px))
        x1 = max(0, int(px1 - margin_px))
        x2 = min(W, int(px2 + margin_px))
        if y1 >= y2 or x1 >= x2:
            continue
        if equipment_mask[y1:y2, x1:x2].any():
            return True
    return False


def _nearest_mask_to_bbox(
    person_box: Tuple[float, float, float, float],
    contour_pts: np.ndarray,
) -> Tuple[Tuple[int, int], Tuple[int, int], float]:
    """사람 bbox와 설비 contour 사이 최근접 점 쌍 + 거리 반환.

    Returns:
        (bbox측 점, contour측 점, 거리px)
    """
    px1, py1, px2, py2 = person_box
    # contour 점마다 bbox까지 최단거리 계산 (clamp)
    cx = contour_pts[:, 0].astype(float)
    cy = contour_pts[:, 1].astype(float)
    bx = np.clip(cx, px1, px2)
    by = np.clip(cy, py1, py2)
    dists = np.hypot(cx - bx, cy - by)
    idx = int(dists.argmin())
    pt_contour = (int(cx[idx]), int(cy[idx]))
    pt_bbox = (int(bx[idx]), int(by[idx]))
    return pt_bbox, pt_contour, float(dists[idx])


def _dist_to_color(dist: float, margin_px: float) -> Tuple[int, int, int]:
    """거리 → BGR 색상. 가까울수록 빨강, 멀수록 초록."""
    max_dist = margin_px * 8
    t = min(dist / max_dist, 1.0)  # 0=충돌(빨강), 1=멀리(초록)
    if t < 0.5:
        r = 255
        g = int(255 * (t * 2))
    else:
        r = int(255 * (1 - (t - 0.5) * 2))
        g = 255
    return (0, g, r)


def _draw_proximity_line(
    viz: np.ndarray,
    person_boxes: List[Tuple[float, float, float, float]],
    eq_mask: np.ndarray | None,
    margin_px: float,
) -> np.ndarray:
    """사람↔설비 최단 거리 연결선: 거리에 따라 초록→노랑→빨강 그라데이션."""
    if eq_mask is None or not person_boxes:
        return viz

    mask_u8 = eq_mask.astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return viz
    all_pts = np.vstack(contours).squeeze()
    if all_pts.ndim != 2:
        return viz

    for pb in person_boxes:
        pt_bbox, pt_cont, dist = _nearest_mask_to_bbox(pb, all_pts)

        color = _dist_to_color(dist, margin_px)

        # 그라데이션 선: 설비 쪽(빨강) → 사람 쪽(초록)
        dx = pt_bbox[0] - pt_cont[0]
        dy = pt_bbox[1] - pt_cont[1]
        n_seg = max(int(dist / 3), 2)
        for i in range(n_seg):
            t0 = i / n_seg
            t1 = (i + 1) / n_seg
            p0 = (int(pt_cont[0] + dx * t0), int(pt_cont[1] + dy * t0))
            p1 = (int(pt_cont[0] + dx * t1), int(pt_cont[1] + dy * t1))
            seg_color = _dist_to_color(dist * t1, margin_px)
            cv2.line(viz, p0, p1, seg_color, 3, cv2.LINE_AA)

        # 양 끝 원
        cv2.circle(viz, pt_cont, 5, (0, 0, 255), -1)
        cv2.circle(viz, pt_bbox, 5, (0, 255, 0), -1)

        # 거리 텍스트
        mid = ((pt_bbox[0] + pt_cont[0]) // 2, (pt_bbox[1] + pt_cont[1]) // 2)
        label = f"{dist:.0f}px"
        cv2.putText(viz, label, (mid[0] + 6, mid[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(viz, label, (mid[0] + 6, mid[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    return viz


def _has_collision_bbox(
    person_boxes: List[Tuple[float, float, float, float]],
    equipment_boxes: List[Tuple[float, float, float, float]],
    margin_px: float = 30.0,
) -> bool:
    """(Fallback) 사람 bbox와 설비 bbox가 겹치거나 최소 거리 <= margin_px이면 충돌."""
    for pb in person_boxes:
        px1, py1, px2, py2 = pb
        pe1, pe2, pe3, pe4 = _box_expand(px1, py1, px2, py2, margin_px)
        for eb in equipment_boxes:
            ex1, ey1, ex2, ey2 = eb
            iou = _iou_xyxy((pe1, pe2, pe3, pe4), (ex1, ey1, ex2, ey2))
            if iou > 0.0:
                return True
            dist = _min_distance_xyxy(pb, (ex1, ey1, ex2, ey2))
            if dist <= margin_px:
                return True
    return False


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description="작업자–설비 충돌 감지 (Gradio 폴리곤 ROI → SAM3 추적 + YOLO 사람)",
    )
    ap.add_argument("--video", type=str, default=DEFAULT_VIDEO)
    ap.add_argument(
        "--roi-json", type=str, default=DEFAULT_ROI_JSON,
        help="ROI 폴리곤 JSON 경로 (Gradio에서 생성). polygons[0].points 또는 points_used 사용",
    )
    ap.add_argument("--person-weights", type=str, default=DEFAULT_PERSON_WEIGHTS)
    ap.add_argument(
        "--tracker", type=str, default="sam3",
        choices=["sam3", "polygon"],
        help="설비 추적: sam3(text grounding+ROI필터) / polygon(ROI 고정 마스크)",
    )
    ap.add_argument("--text-prompt", type=str,
                    default="rope . cable . wire . hose . chain . strap .",
                    help="SAM3 text grounding 프롬프트 (마침표로 구분)")
    ap.add_argument("--sam3-lib", type=str, default="/workspace/third_party/sam3", help="SAM3 패키지 루트")
    ap.add_argument("--sam3-ckpt", type=str, default="", help="SAM3 비디오 체크포인트. 비우면 자동 탐색")
    ap.add_argument("--collision-margin", type=float, default=120.0,
                    help="충돌 판정 마진(px). 사람 bbox를 이만큼 확장한 뒤 설비 seg mask와 겹침 판정. "
                         "YOLO bbox가 팔/손 끝을 포함하지 않으므로 넉넉하게 설정")
    ap.add_argument("--output-dir", type=str, default="")
    ap.add_argument("--safe-gif", type=str, default=DEFAULT_SAFE_GIF)
    ap.add_argument("--alarm-gif", type=str, default=DEFAULT_ALARM_GIF)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--person-conf", type=float, default=0.35)
    ap.add_argument("--gif-size", type=int, default=144)
    ap.add_argument("--gif-fps", type=float, default=25.0)
    ap.add_argument("--alarm-hold-seconds", type=float, default=7.0)
    ap.add_argument("--red-overlay-alpha", type=float, default=0.35,
                    help="알람 시 빨간 오버레이 투명도")
    args = ap.parse_args()

    video_path = Path(maybe_remap_path(args.video))
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    YOLO = _import_yolo()
    person_model = YOLO(maybe_remap_path(args.person_weights))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ROI 폴리곤 로드 → 초기 bbox 추출
    roi_json = maybe_remap_path(args.roi_json)
    if not Path(roi_json).exists():
        raise RuntimeError(f"ROI JSON 파일이 없습니다: {roi_json}")
    roi_contour = load_polygon_from_json(roi_json, W, H)
    roi_mask_static = polygon_to_mask(roi_contour, H, W)
    x, y, w, h = cv2.boundingRect(roi_contour)
    initial_bbox: Tuple[float, float, float, float] = (float(x), float(y), float(x + w), float(y + h))
    print(f"[ROI] 폴리곤 로드: {args.roi_json} → 초기 bbox ({x}, {y}, {x+w}, {y+h})")
    print(f"[Tracker] backend: {args.tracker}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    equipment_tracker = _create_equipment_tracker(
        args.tracker,
        initial_bbox,
        roi_contour,
        W, H,
        video_path=video_path,
        num_frames=total_frames,
        text_prompt=args.text_prompt,
        sam3_lib=args.sam3_lib,
        sam3_ckpt=args.sam3_ckpt or "",
    )

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    out_dir = (
        Path(maybe_remap_path(args.output_dir))
        if args.output_dir
        else Path("/workspace/output_jskim") / f"equipment_collision_sam3_{video_path.stem}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "output_video.mp4"

    safe_gif = GifIndicator(args.safe_gif, fps=float(args.gif_fps))
    alarm_gif = GifIndicator(args.alarm_gif, fps=float(args.gif_fps))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    last_alarm_t = -1e9
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t_sec = frame_idx / max(fps, 1e-6)

        # ── 사람 검출 (매 프레임) ──
        res = person_model.predict(
            source=frame, imgsz=args.imgsz, conf=args.person_conf,
            classes=[0], verbose=False,
        )
        person_boxes: List[Tuple[float, float, float, float]] = []
        if res and res[0].boxes is not None:
            xyxy = res[0].boxes.xyxy.cpu().numpy()
            for i in range(len(xyxy)):
                bx1, by1, bx2, by2 = xyxy[i]
                person_boxes.append((float(bx1), float(by1), float(bx2), float(by2)))

        # ── 설비: 트래커로 bbox/mask 갱신 ──
        tracked_bbox, track_ok = equipment_tracker.update(frame, frame_idx)
        eq_mask: Optional[np.ndarray] = getattr(equipment_tracker, "last_mask", None)

        # ── 충돌 판정: mask 기반 우선, mask 없으면 bbox fallback ──
        if eq_mask is not None:
            collision = _has_mask_collision(
                person_boxes, eq_mask, margin_px=args.collision_margin,
            )
        else:
            collision = _has_collision_bbox(
                person_boxes, [tracked_bbox], margin_px=args.collision_margin,
            )
        alarm_on = collision
        if alarm_on:
            last_alarm_t = t_sec
        if (t_sec - last_alarm_t) <= args.alarm_hold_seconds and last_alarm_t > -1e8:
            alarm_on = True

        # ── 시각화 ──
        viz = frame.copy()

        # 알람 시 빨간 오버레이
        if alarm_on:
            alpha = max(0.0, min(1.0, args.red_overlay_alpha))
            red = np.zeros_like(viz)
            red[:] = (0, 0, 255)
            viz = cv2.addWeighted(red, alpha, viz, 1.0 - alpha, 0)

        # SAM3 세그멘테이션 마스크 시각화
        if eq_mask is not None:
            # 반투명 채움
            mask_color = (0, 0, 255) if alarm_on else (0, 180, 255)  # 충돌 시 빨강, 평상시 주황
            mask_overlay = viz.copy()
            mask_overlay[eq_mask] = mask_color
            cv2.addWeighted(mask_overlay, 0.4, viz, 0.6, 0, viz)
            # contour 윤곽선
            mask_u8 = eq_mask.astype(np.uint8) * 255
            contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour_color = (0, 0, 255) if alarm_on else (0, 140, 255)
            cv2.drawContours(viz, contours, -1, contour_color, 2)

        # 사람 bbox
        for (px1, py1, px2, py2) in person_boxes:
            col = (0, 0, 255) if alarm_on else (0, 255, 0)
            cv2.rectangle(viz, (int(px1), int(py1)), (int(px2), int(py2)), col, 2)

        # 사람↔설비 거리 연결선 (그라데이션)
        viz = _draw_proximity_line(viz, person_boxes, eq_mask, args.collision_margin)

        # 상태 카드
        status_txt = "COLLISION" if alarm_on else "SAFE"
        viz = draw_status_card(
            viz,
            title="WORKER-EQUIPMENT COLLISION",
            rows=[
                ("Persons:", str(len(person_boxes))),
                ("Equipment:", "1"),
                ("Status:", status_txt),
            ],
            status_txt=status_txt,
        )

        # GIF 아이콘
        icon = (alarm_gif if alarm_on else safe_gif).render(t_seconds=t_sec, size=args.gif_size)
        overlay_bgra(viz, icon, 15, H - args.gif_size - 15)

        writer.write(viz)
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"[OK] Saved: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
