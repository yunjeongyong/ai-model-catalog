#!/usr/bin/env python3
"""
Cargo Collapse Indicator (M-15: 적재물 쓰러짐 감지) — SOS version.

Pipeline:  SAM3 Detection + Background Subtraction + State Change Event
  1) SAM3 Detection  → Forklift, Person, Cardboard Box 검출 (텍스트 프롬프트)
  2) Background Subtraction  → 바닥 ROI에 새로 나타난 물체(낙하 적재물) 감지
  3) State Change Event  → 바닥 박스 수 증가 + 면적 급증 시 COLLAPSE 이벤트

SOS 등급: 사람이 위험에 처한 경우 (적재물 쓰러짐)
  - 알람 시 전체 화면 빨간 오버레이 + Sos animation.gif

Usage:
  python run_cargo_collapse_indicator.py \\
    --video /path/to/warehouse.mp4 \\
    --polygon-json /path/to/roi.json \\
    --out-dir /path/to/output
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import List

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
# ROI helpers
# ---------------------------------------------------------------------------

def _load_polygon(json_path: str, *, frame_w: int, frame_h: int) -> List[np.ndarray]:
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    pts_list: List[List[List[float]]] = []
    polys = data.get("polygons")
    if isinstance(polys, list) and polys:
        for poly in polys:
            if isinstance(poly, dict) and isinstance(poly.get("points"), list):
                pts = poly["points"]
                if len(pts) >= 3:
                    pts_list.append(pts)
    if not pts_list:
        pts = data.get("points_used")
        if isinstance(pts, list) and len(pts) >= 3:
            pts_list = [pts]
    if not pts_list:
        raise ValueError(f"No valid polygon in {json_path}")
    img_size = data.get("image_size")
    src_w = int(img_size[0]) if isinstance(img_size, list) and len(img_size) == 2 else frame_w
    src_h = int(img_size[1]) if isinstance(img_size, list) and len(img_size) == 2 else frame_h
    contours: List[np.ndarray] = []
    for pts in pts_list:
        arr = np.array(
            [[float(p[0]) / src_w * frame_w, float(p[1]) / src_h * frame_h] for p in pts if len(p) >= 2],
            dtype=np.int32,
        )
        if len(arr) >= 3:
            contours.append(arr.reshape((-1, 1, 2)))
    if not contours:
        raise ValueError(f"Empty polygon after conversion: {json_path}")
    return contours


def _build_roi_mask(contours: List[np.ndarray], *, w: int, h: int) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    if contours:
        cv2.fillPoly(mask, contours, 255)
    return mask


def _bbox_center_in_roi(mask: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> bool:
    H, W = mask.shape[:2]
    cx = max(0, min(W - 1, (x1 + x2) // 2))
    cy = max(0, min(H - 1, (y1 + y2) // 2))
    return bool(mask[cy, cx] > 0)


# ---------------------------------------------------------------------------
# GIF overlay
# ---------------------------------------------------------------------------

def _overlay_bgra(dst: np.ndarray, src: np.ndarray, x: int, y: int) -> None:
    if src is None or src.ndim != 3 or src.shape[2] != 4:
        return
    H, W = dst.shape[:2]
    h, w = src.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(W, x + w), min(H, y + h)
    if x1 >= x2 or y1 >= y2:
        return
    roi = dst[y1:y2, x1:x2]
    crop = src[(y1 - y):(y2 - y), (x1 - x):(x2 - x)]
    alpha = crop[:, :, 3:4].astype(np.float32) / 255.0
    roi[:] = ((1.0 - alpha) * roi.astype(np.float32) + alpha * crop[:, :, :3].astype(np.float32)).astype(np.uint8)


class GifIndicator:
    def __init__(self, gif_path: str, fps: float = 25.0):
        from PIL import Image, ImageSequence
        self.fps = fps
        self.frames: list[np.ndarray] = []
        p = Path(gif_path)
        if not p.exists():
            return
        with Image.open(p) as im:
            for f in ImageSequence.Iterator(im):
                rgba = np.array(f.convert("RGBA"))
                self.frames.append(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))

    def render(self, t_sec: float, size: int) -> np.ndarray | None:
        if not self.frames:
            return None
        idx = int((t_sec * self.fps) % len(self.frames))
        return cv2.resize(self.frames[idx], (size, size), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# Status card — SOS style
# ---------------------------------------------------------------------------

def _draw_status_card(
    bgr: np.ndarray,
    *,
    status: str,
    floor_area_pct: float,
) -> np.ndarray:
    is_alarm = status.upper() != "SAFE"
    accent = (255, 90, 90, 255) if is_alarm else (130, 220, 130, 255)
    try:
        from PIL import Image, ImageDraw, ImageFont
        h, w = bgr.shape[:2]
        base = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        dejavu_b = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        dejavu = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
        scale = w / 1280.0
        ft_title = ImageFont.truetype(dejavu_b, int(20 * scale))
        ft_label = ImageFont.truetype(dejavu, int(15 * scale))
        ft_value = ImageFont.truetype(dejavu_b, int(17 * scale))
        cx, cy = int(16 * scale), int(16 * scale)
        cw = int(360 * scale)
        pad = int(14 * scale)
        row_h = int(22 * scale)
        title_h = int(26 * scale)
        rows = [
            ("Status", status.upper(), accent),
            ("Fall Rate", f"{floor_area_pct:.1f}%", (255, 80, 80, 255) if is_alarm else (200, 200, 200, 255)),
        ]
        ch_card = pad + title_h + int(6 * scale) + len(rows) * row_h + pad
        try:
            draw.rounded_rectangle((cx, cy, cx + cw, cy + ch_card), radius=int(10 * scale), fill=(20, 30, 35, 180))
        except Exception:
            draw.rectangle((cx, cy, cx + cw, cy + ch_card), fill=(20, 30, 35, 180))
        draw.text((cx + pad, cy + pad), "COLLAPSE MONITOR", font=ft_title, fill=(230, 230, 230, 255))
        div_y = cy + pad + title_h
        draw.line((cx + int(12 * scale), div_y, cx + cw - int(12 * scale), div_y), fill=(255, 255, 255, 120), width=1)
        ry = div_y + int(7 * scale)
        for label, val, color in rows:
            draw.text((cx + pad, ry), f"{label}:", font=ft_label, fill=(180, 180, 180, 255))
            bbox_t = draw.textbbox((0, 0), val, font=ft_value)
            vw = bbox_t[2] - bbox_t[0]
            draw.text((cx + cw - pad - vw, ry - 1), val, font=ft_value, fill=color)
            ry += row_h
        out = Image.alpha_composite(base, overlay).convert("RGB")
        return cv2.cvtColor(np.array(out), cv2.COLOR_RGB2BGR)
    except Exception:
        cv2.rectangle(bgr, (14, 14), (370, 160), (20, 30, 35), -1)
        _put_pil_text(bgr, "COLLAPSE MONITOR", (28, 22), font_size=14, color_bgr=(230, 230, 230), bold=True)
        _put_pil_text(bgr, f"Status: {status}", (28, 48), font_size=13,
                      color_bgr=(0, 0, 255) if is_alarm else (0, 200, 0), bold=True)
        return bgr


# ---------------------------------------------------------------------------
# SAM3 Detector wrapper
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

    def _parse_masks_scores(self, out):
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
        return masks_np, s_list

    def detect(self, frame_bgr: np.ndarray, prompts: dict[str, str]) -> dict[str, list[tuple[int, int, int, int, float]]]:
        from PIL import Image

        pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        state = self._processor.set_image(pil)

        results: dict[str, list[tuple[int, int, int, int, float]]] = {}
        for label, prompt in prompts.items():
            detections: list[tuple[int, int, int, int, float]] = []
            try:
                out = self._processor.set_text_prompt(state=state, prompt=prompt)
                masks_np, s_list = self._parse_masks_scores(out)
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

    def detect_floor_mask(self, frame_bgr: np.ndarray, prompt: str = "concrete floor") -> np.ndarray:
        from PIL import Image
        h, w = frame_bgr.shape[:2]
        combined = np.zeros((h, w), dtype=np.uint8)
        pil = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        state = self._processor.set_image(pil)
        try:
            out = self._processor.set_text_prompt(state=state, prompt=prompt)
            masks_np, s_list = self._parse_masks_scores(out)
            n = min(len(masks_np), len(s_list)) if len(masks_np) > 0 else 0
            for i in range(n):
                if float(s_list[i]) < self.conf_th:
                    continue
                mask = masks_np[i]
                if mask.ndim == 3:
                    mask = mask[0]
                combined[mask > 0.5] = 255
        except Exception:
            pass
        return combined


# ---------------------------------------------------------------------------
# Background subtraction for floor objects
# ---------------------------------------------------------------------------

class FloorObjectDetector:
    def __init__(
        self,
        roi_mask: np.ndarray,
        *,
        blur_ksize: int = 15,
        bg_learn_frames: int = 36,
        diff_threshold: int = 30,
        min_contour_area: int = 3000,
        morph_ksize: int = 9,
    ):
        self.roi_mask = roi_mask
        self.blur_ksize = blur_ksize | 1
        self.bg_learn_frames = bg_learn_frames
        self.diff_threshold = diff_threshold
        self.min_contour_area = min_contour_area
        self._bg_accum: list[np.ndarray] = []
        self._bg_model: np.ndarray | None = None
        self._roi_total_pixels = int(np.sum(roi_mask > 0))
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_ksize, morph_ksize))

    @property
    def is_ready(self) -> bool:
        return self._bg_model is not None

    def feed_background(self, gray: np.ndarray) -> bool:
        blurred = cv2.GaussianBlur(gray, (self.blur_ksize, self.blur_ksize), 0)
        self._bg_accum.append(blurred.astype(np.float32))
        if len(self._bg_accum) >= self.bg_learn_frames:
            self._bg_model = np.mean(self._bg_accum, axis=0).astype(np.uint8)
            self._bg_accum = []
            return True
        return False

    def detect(
        self, gray: np.ndarray, exclude_boxes: list[tuple[int, int, int, int]] | None = None
    ) -> tuple[list[np.ndarray], float]:
        if self._bg_model is None:
            return [], 0.0
        blurred = cv2.GaussianBlur(gray, (self.blur_ksize, self.blur_ksize), 0)
        diff = cv2.absdiff(self._bg_model, blurred)
        _, thresh = cv2.threshold(diff, self.diff_threshold, 255, cv2.THRESH_BINARY)
        thresh = cv2.bitwise_and(thresh, thresh, mask=self.roi_mask)
        if exclude_boxes:
            exclude_mask = np.zeros_like(thresh)
            for x1, y1, x2, y2 in exclude_boxes:
                pad = 20
                cv2.rectangle(exclude_mask,
                              (max(0, x1 - pad), max(0, y1 - pad)),
                              (min(thresh.shape[1], x2 + pad), min(thresh.shape[0], y2 + pad)),
                              255, -1)
            thresh = cv2.bitwise_and(thresh, cv2.bitwise_not(exclude_mask))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, self._kernel)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, self._kernel)
        contours_raw, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in contours_raw if cv2.contourArea(c) >= self.min_contour_area]
        changed_pixels = int(np.sum(thresh > 0))
        change_pct = (changed_pixels / max(1, self._roi_total_pixels)) * 100.0
        return contours, change_pct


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

SAM3_PROMPTS = {
    "forklift": "forklift",
    "person": "person",
    "box": "cardboard box",
}

BOX_COLORS = {
    "forklift": (255, 200, 0),
    "person":   (0, 255, 0),
    "box":      (0, 200, 255),
}

HARDCODED_ROI = [
    (738, 298), (1170, 277), (815, 423), (782, 475),
    (804, 740), (776, 958), (735, 971), (749, 1070),
    (1657, 1068), (1437, 739), (1345, 626), (1288, 547),
    (1276, 501), (924, 362), (883, 295),
]

def main() -> int:
    ap = argparse.ArgumentParser(description="Cargo collapse indicator (M-15) — SOS version")
    ap.add_argument("--video", required=True)
    ap.add_argument("--polygon-json", default="",
                    help="Optional polygon JSON; if omitted, uses hardcoded ROI")
    ap.add_argument("--out-dir", default="/raid/DATA/yyj/yyj/aimodels/output")
    ap.add_argument("--out-name", default="")

    ap.add_argument("--sam3-lib", default="/raid/DATA/yyj/yyj/detection_task/third_party/sam3")
    ap.add_argument("--sam3-ckpt", default="/raid/DATA/yyj/yyj/detection_task/models/sam3/sam3.pt")
    ap.add_argument("--sam3-conf", type=float, default=0.25, help="SAM3 confidence threshold")
    ap.add_argument("--sam3-every", type=int, default=6,
                    help="Run SAM3 every N frames (others reuse last result)")

    ap.add_argument("--safe-gif", default="/raid/DATA/yyj/yyj/aimodels/data/animation/Green Security Camera.gif")
    ap.add_argument("--alarm-gif", default="/raid/DATA/yyj/yyj/aimodels/data/animation/Alert.gif")
    ap.add_argument("--gif-size", type=int, default=120)
    ap.add_argument("--gif-margin", type=int, default=12)

    ap.add_argument("--polygon-alpha", type=float, default=0.12)
    ap.add_argument("--bg-learn-sec", type=float, default=1.5)
    ap.add_argument("--diff-threshold", type=int, default=30)
    ap.add_argument("--collapse-area-pct", type=float, default=0.5,
                    help="Floor delta %% to trigger collapse (sudden change)")
    ap.add_argument("--collapse-hold-frames", type=int, default=3)
    ap.add_argument("--alarm-hold-sec", type=float, default=99.0)

    ap.add_argument("--red-overlay-alpha", type=float, default=0.35,
                    help="SOS red overlay intensity 0~1 (default 0.35)")
    ap.add_argument("--mask-regions", type=str, default="",
                    help="Comma-separated mask regions as x1:y1:x2:y2, e.g. '0:0:400:40,1680:1050:1920:1080'")
    args = ap.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = args.out_name or f"collapse_M15_{video_path.stem}.mp4"
    out_path = out_dir / out_name

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    mask_regions: list[tuple[int, int, int, int]] = []
    if args.mask_regions.strip():
        for part in args.mask_regions.split(","):
            coords = part.strip().split(":")
            if len(coords) == 4:
                mask_regions.append(tuple(int(c) for c in coords))
    if mask_regions:
        print(f"[INFO] Masking {len(mask_regions)} region(s): {mask_regions}")

    sam3 = Sam3Detector(args.sam3_ckpt, args.sam3_lib, conf_th=args.sam3_conf)

    ret_first, first_frame = cap.read()
    if not ret_first:
        raise RuntimeError("Cannot read first frame")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    print("[INFO] Detecting floor with SAM3...")
    floor_mask_sam3 = sam3.detect_floor_mask(first_frame, "concrete floor")
    floor_pixel_count = int(np.sum(floor_mask_sam3 > 0))

    if floor_pixel_count > 1000:
        roi_mask = floor_mask_sam3
        contours_roi, _ = cv2.findContours(floor_mask_sam3, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        print(f"[INFO] SAM3 floor detected: {floor_pixel_count} pixels, {len(contours_roi)} contour(s)")
    else:
        print("[WARN] SAM3 floor detection insufficient, falling back to hardcoded ROI")
        if args.polygon_json and Path(args.polygon_json).exists():
            contours_roi = _load_polygon(args.polygon_json, frame_w=W, frame_h=H)
        else:
            pts = np.array(HARDCODED_ROI, dtype=np.int32).reshape((-1, 1, 2))
            contours_roi = [pts]
        roi_mask = _build_roi_mask(contours_roi, w=W, h=H)
        floor_mask_sam3 = roi_mask

    floor_det = FloorObjectDetector(
        roi_mask,
        bg_learn_frames=int(args.bg_learn_sec * fps),
        diff_threshold=args.diff_threshold,
    )

    safe_gif = GifIndicator(args.safe_gif)
    alarm_gif = GifIndicator(args.alarm_gif)

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot create VideoWriter: {out_path}")

    alarm_on = False
    last_alarm_sec = -1e9
    above_threshold_count = 0
    frame_idx = 0
    last_sam3_result: dict[str, list] = {"forklift": [], "person": [], "box": []}

    delta_window_size = int(fps * 1.5)
    change_history: list[float] = []

    print(f"[INFO] Video: {video_path.name} ({W}x{H} @ {fps:.1f}fps, {total_frames} frames)")
    print(f"[INFO] ROI polygons: {len(contours_roi)}")
    print(f"[INFO] SAM3 every {args.sam3_every} frames, conf >= {args.sam3_conf}")
    print(f"[INFO] Collapse threshold: floor delta >= {args.collapse_area_pct:.1f}%")
    print(f"[INFO] Alert level: SOS (red overlay alpha={args.red_overlay_alpha})")
    print(f"[INFO] Output: {out_path}")

    t_start = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            for mx1, my1, mx2, my2 in mask_regions:
                roi_region = frame[my1:my2, mx1:mx2]
                if roi_region.size > 0:
                    blurred = cv2.GaussianBlur(roi_region, (31, 31), 15)
                    frame[my1:my2, mx1:mx2] = blurred

            t_sec = frame_idx / max(fps, 1e-6)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            if frame_idx % args.sam3_every == 0:
                sam3_t0 = time.time()
                last_sam3_result = sam3.detect(frame, SAM3_PROMPTS)
                sam3_dt = time.time() - sam3_t0
                if frame_idx % (args.sam3_every * 4) == 0:
                    n_forklift = len(last_sam3_result.get("forklift", []))
                    n_person = len(last_sam3_result.get("person", []))
                    n_box = len(last_sam3_result.get("box", []))
                    print(f"  [SAM3] f{frame_idx} t={t_sec:.1f}s  "
                          f"forklift={n_forklift} person={n_person} box={n_box}  "
                          f"({sam3_dt:.1f}s)")

            forklifts = last_sam3_result.get("forklift", [])
            persons = last_sam3_result.get("person", [])
            boxes = last_sam3_result.get("box", [])

            boxes_on_floor = [
                (x1, y1, x2, y2, sc) for x1, y1, x2, y2, sc in boxes
                if _bbox_center_in_roi(roi_mask, x1, y1, x2, y2)
            ]

            floor_contours: list[np.ndarray] = []
            floor_change_pct = 0.0

            if not floor_det.is_ready:
                just_ready = floor_det.feed_background(gray)
                if just_ready:
                    print(f"[INFO] Background model ready at t={t_sec:.2f}s")
            else:
                exclude = [(x1, y1, x2, y2) for x1, y1, x2, y2, _ in forklifts + persons]
                floor_contours, floor_change_pct = floor_det.detect(gray, exclude)

            change_history.append(floor_change_pct)
            if len(change_history) > delta_window_size:
                change_history.pop(0)

            floor_delta = 0.0
            if len(change_history) >= delta_window_size:
                old_avg = sum(change_history[:delta_window_size // 3]) / max(1, delta_window_size // 3)
                new_avg = sum(change_history[-delta_window_size // 3:]) / max(1, delta_window_size // 3)
                floor_delta = max(0.0, new_avg - old_avg)

            if frame_idx % (args.sam3_every * 4) == 0 and floor_det.is_ready:
                print(f"  [FLOOR] f{frame_idx} t={t_sec:.1f}s  "
                      f"change={floor_change_pct:.2f}%  delta={floor_delta:.2f}%  contours={len(floor_contours)}")

            if floor_delta >= args.collapse_area_pct:
                above_threshold_count += 1
            else:
                above_threshold_count = max(0, above_threshold_count - 1)

            if not alarm_on and above_threshold_count >= args.collapse_hold_frames:
                alarm_on = True
                last_alarm_sec = t_sec
                print(f"[SOS] Collapse detected at t={t_sec:.2f}s "
                      f"(delta={floor_delta:.1f}%, change={floor_change_pct:.1f}%)")

            if alarm_on:
                last_alarm_sec = max(last_alarm_sec, t_sec)

            hold_active = alarm_on and (t_sec - last_alarm_sec) <= args.alarm_hold_sec
            currently_alarm = alarm_on and hold_active

            # --- Visualize ---
            viz = frame.copy()

            # Floor mask overlay
            floor_overlay = viz.copy()
            floor_color = (0, 0, 255) if currently_alarm else (80, 200, 120)
            floor_overlay[floor_mask_sam3 > 0] = floor_color
            alpha = args.polygon_alpha * 1.8 if currently_alarm else args.polygon_alpha
            viz = cv2.addWeighted(viz, 1 - alpha, floor_overlay, alpha, 0)
            edge = cv2.Canny(floor_mask_sam3, 50, 150)
            edge_color = (0, 0, 255) if currently_alarm else (120, 255, 180)
            viz[edge > 0] = edge_color

            show_contours = floor_delta >= 0.3 or currently_alarm
            if floor_contours and show_contours:
                if currently_alarm:
                    fc_color = (0, 0, 255)
                    label = "COLLAPSE"
                else:
                    fc_color = (0, 200, 0)
                    label = "MONITORING"
                for fc in floor_contours:
                    x, y, bw, bh = cv2.boundingRect(fc)
                    cv2.rectangle(viz, (x, y), (x + bw, y + bh), fc_color, 2)
                    lbl_scale = min(W, H) / 1080.0
                    fs = max(10, int(13 * lbl_scale))
                    lx, ly = x, max(0, y - int(6 * lbl_scale))
                    _put_pil_text(viz, label, (lx, ly - fs), font_size=fs, color_bgr=fc_color, bold=True)

            status_txt = "SOS - COLLAPSE" if currently_alarm else "SAFE"
            viz = _draw_status_card(
                viz,
                status=status_txt,
                floor_area_pct=floor_delta,
            )

            gif = (alarm_gif if currently_alarm else safe_gif).render(t_sec, args.gif_size)
            if gif is not None:
                _overlay_bgra(viz, gif, args.gif_margin, H - args.gif_size - args.gif_margin)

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
