"""Stage 4: Smart 9:16 reframing with face tracking (MediaPipe / OpenCV) and safe fallbacks."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import config

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ReframePlan:
    """Computed crop/layout decision for a single clip segment."""

    mode: Literal["face_crop", "center_crop", "blurred_bg"]
    crop_x: int  # Left offset in source video coordinates (used for crop modes)
    crop_w: int
    crop_h: int
    src_w: int
    src_h: int
    face_detected_ratio: float


def _detect_face_centers_mediapipe(
    video_path: Path, start: float, end: float, sample_step_sec: float = 0.5
) -> tuple[list[float], int, int, int] | None:
    """Try detecting face X-centers (0.0–1.0 normalized) using MediaPipe if installed."""
    try:
        import cv2
        import mediapipe as mp  # type: ignore
    except ImportError:
        return None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    try:
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step_frames = max(1, int(fps * sample_step_sec))
        start_frame = max(0, int(start * fps))
        end_frame = max(start_frame + 1, int(end * fps))

        centers: list[float] = []
        total_sampled = 0

        mp_fd = mp.solutions.face_detection
        with mp_fd.FaceDetection(model_selection=1, min_detection_confidence=0.5) as detector:
            frame_idx = start_frame
            while frame_idx < end_frame:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ok, frame = cap.read()
                if not ok:
                    break
                total_sampled += 1
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = detector.process(rgb)
                if results.detections:
                    # Pick the largest (most prominent) face bounding box.
                    best = max(
                        results.detections,
                        key=lambda d: d.location_data.relative_bounding_box.width
                        * d.location_data.relative_bounding_box.height,
                    )
                    bb = best.location_data.relative_bounding_box
                    cx = float(bb.xmin + bb.width / 2.0)
                    centers.append(min(max(cx, 0.0), 1.0))
                frame_idx += step_frames
        return centers, total_sampled, src_w, src_h
    finally:
        cap.release()


def _detect_face_centers_opencv(
    video_path: Path, start: float, end: float, sample_step_sec: float = 0.5
) -> tuple[list[float], int, int, int] | None:
    """Fallback face detection using OpenCV Haar cascade if MediaPipe is unavailable."""
    try:
        import cv2
    except ImportError:
        return None

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        return None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None

    try:
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step_frames = max(1, int(fps * sample_step_sec))
        start_frame = max(0, int(start * fps))
        end_frame = max(start_frame + 1, int(end * fps))

        centers: list[float] = []
        total_sampled = 0

        frame_idx = start_frame
        while frame_idx < end_frame:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok:
                break
            total_sampled += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(48, 48))
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
                cx = float(x + w / 2.0) / float(src_w) if src_w else 0.5
                centers.append(min(max(cx, 0.0), 1.0))
            frame_idx += step_frames
        return centers, total_sampled, src_w, src_h
    finally:
        cap.release()


def smooth_centers(centers: list[float], alpha: float = config.FACE_SMOOTHING_ALPHA) -> float:
    """Apply exponential moving average smoothing to stabilize the crop window center."""
    if not centers:
        return 0.5
    smoothed = centers[0]
    for c in centers[1:]:
        smoothed = alpha * c + (1.0 - alpha) * smoothed
    return min(max(smoothed, 0.0), 1.0)


def compute_reframe_plan(
    video_path: Path,
    start: float,
    end: float,
    src_w: int,
    src_h: int,
    no_face_fallback: Optional[Literal["blurred_bg", "center"]] = None,
    enable_tracking: bool = True,
) -> ReframePlan:
    """Compute a stable 9:16 crop or blurred-background layout for a single clip range."""
    fallback = no_face_fallback or config.DEFAULT_NO_FACE_FALLBACK
    target_ratio = config.OUTPUT_WIDTH / config.OUTPUT_HEIGHT  # 9/16 = 0.5625
    src_ratio = src_w / src_h if src_h else 16.0 / 9.0

    # Ideal 9:16 crop dimensions inside the source frame
    if src_ratio > target_ratio:
        crop_h = src_h
        crop_w = int(round(src_h * target_ratio))
    else:
        crop_w = src_w
        crop_h = int(round(src_w / target_ratio))

    # Ensure even dimensions for yuv420p encoding.
    crop_w = max(2, crop_w - (crop_w % 2))
    crop_h = max(2, crop_h - (crop_h % 2))
    center_crop_x = max(0, (src_w - crop_w) // 2)

    centers: list[float] = []
    total_sampled = 0

    if enable_tracking and src_ratio > target_ratio:
        detected = _detect_face_centers_mediapipe(video_path, start, end)
        if detected is None:
            detected = _detect_face_centers_opencv(video_path, start, end)
        if detected is not None:
            centers, total_sampled, _, _ = detected

    ratio = (len(centers) / total_sampled) if total_sampled > 0 else 0.0

    if centers and ratio >= 0.2:
        smoothed_cx = smooth_centers(centers)
        raw_x = int(round(smoothed_cx * src_w - crop_w / 2.0))
        crop_x = min(max(raw_x, 0), max(0, src_w - crop_w))
        crop_x -= crop_x % 2
        logger.info(
            "Face tracked (%.0f%% frames) -> crop_x=%d, crop=%dx%d",
            ratio * 100,
            crop_x,
            crop_w,
            crop_h,
        )
        return ReframePlan(
            mode="face_crop",
            crop_x=crop_x,
            crop_w=crop_w,
            crop_h=crop_h,
            src_w=src_w,
            src_h=src_h,
            face_detected_ratio=round(ratio, 3),
        )

    # No face detected -> automatic fallback without crashing.
    mode: Literal["center_crop", "blurred_bg"] = (
        "blurred_bg" if fallback == "blurred_bg" else "center_crop"
    )
    logger.info("No prominent face detected (%.0f%% frames) -> fallback mode '%s'", ratio * 100, mode)
    return ReframePlan(
        mode=mode,
        crop_x=center_crop_x,
        crop_w=crop_w,
        crop_h=crop_h,
        src_w=src_w,
        src_h=src_h,
        face_detected_ratio=round(ratio, 3),
    )


def build_reframe_filter(plan: ReframePlan, ass_path: Optional[Path] = None) -> tuple[str, str]:
    """Return (filter_complex_body, output_video_label) for FFmpeg single-pass reframing + subtitle burn."""
    out_w = config.OUTPUT_WIDTH
    out_h = config.OUTPUT_HEIGHT

    def _escape_ass(p: Path) -> str:
        # Escape path characters for FFmpeg subtitles/ass filter syntax.
        s = str(p.resolve()).replace("\\", "/")
        s = s.replace(":", "\\:")
        s = s.replace("'", "\\'")
        return s

    if plan.mode == "blurred_bg":
        base = (
            f"[0:v]split=2[bg][fg];"
            f"[bg]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},gblur=sigma=28,eq=brightness=-0.08[bg_blur];"
            f"[fg]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease[fg_fit];"
            f"[bg_blur][fg_fit]overlay=(W-w)/2:(H-h)/2,setsar=1"
        )
    else:
        base = (
            f"[0:v]crop={plan.crop_w}:{plan.crop_h}:{plan.crop_x}:0,"
            f"scale={out_w}:{out_h}:flags=lanczos,setsar=1"
        )

    if ass_path is not None:
        base += f",ass='{_escape_ass(ass_path)}'"

    base += "[vout]"
    return base, "[vout]"
