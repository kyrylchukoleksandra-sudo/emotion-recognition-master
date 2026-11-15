"""Face landmark detection and analysis using multi-sector grid scanning and robust mirror fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from backend.app.ml.landmarks.alignment import align_face_by_eyes
from backend.app.ml.landmarks.errors import (
    LandmarkExtractionError,
    NoFaceDetectedError,
)

LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "artifacts" / "models" / "face_landmarker.task"


@dataclass(frozen=True)
class FaceDetectionResult:
    aligned_face: np.ndarray
    landmarks_normalized: np.ndarray
    landmarks_pixel: np.ndarray
    bounding_box: tuple[int, int, int, int]
    eye_centers: tuple[tuple[float, float], tuple[float, float]]
    blendshapes: dict[str, float]


class FaceLandmarkDetector:
    """
    Robust face detector that reliably tracks faces in mirrors and complex angles,
    while strictly filtering out false positives (e.g., textures, clothes, backgrounds).
    """

    def __init__(
        self,
        model_path: Optional[Path | str] = None,
        num_faces: int = 10,
        min_face_detection_confidence: float = 0.4,
        min_face_presence_confidence: float = 0.4,
    ) -> None:
        try:
            import mediapipe as mp
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision
        except ImportError as exc:
            raise ImportError(
                "mediapipe is required. Install with `pip install mediapipe`."
            ) from exc

        self._mp = mp

        path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        if not path.is_file():
            raise FileNotFoundError(f"MediaPipe model not found at {path}.")

        base_options = mp_python.BaseOptions(model_asset_path=str(path))
        options = mp_vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=num_faces,
            min_face_detection_confidence=min_face_detection_confidence,
            min_face_presence_confidence=min_face_presence_confidence,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )

        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    def process_frame(
        self,
        frame_rgb: np.ndarray,
        target_size: tuple[int, int] = (224, 224),
    ) -> FaceDetectionResult:
        results = self.process_frame_multi(frame_rgb, target_size=target_size)
        if not results:
            raise NoFaceDetectedError("No face detected in the frame.")
        return results[0]

    def process_frame_multi(
        self,
        frame_rgb: np.ndarray,
        target_size: tuple[int, int] = (224, 224),
    ) -> List[FaceDetectionResult]:
        if frame_rgb is None or frame_rgb.size == 0:
            raise NoFaceDetectedError("Input frame is empty.")

        h, w = frame_rgb.shape[:2]
        bgr_img = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        boxes = []

        def run_detect(img):
            mp_image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(img, dtype=np.uint8),
            )
            return self._landmarker.detect(mp_image)

        for scale in [1.0, 1.5, 0.8]:
            if boxes:
                break
            scaled = cv2.resize(frame_rgb, (int(w * scale), int(h * scale))) if scale != 1.0 else frame_rgb
            det = run_detect(scaled)
            if det.face_landmarks:
                for lm_set in det.face_landmarks:
                    lms_px = np.array([[lm.x * (w * scale), lm.y * (h * scale)] for lm in lm_set])
                    bx = int(np.min(lms_px[:, 0]) / scale)
                    by = int(np.min(lms_px[:, 1]) / scale)
                    bw = int(np.max(lms_px[:, 0]) / scale) - bx
                    bh = int(np.max(lms_px[:, 1]) / scale) - by
                    if bw > 25 and bh > 25:
                        boxes.append((bx, by, bw, bh))

        if not boxes:
            sectors = [
                (0, 0, w // 2, h // 2),        
                (w // 2, 0, w, h // 2),        
                (0, h // 2, w // 2, h),        
                (w // 4, h // 4, 3 * w // 4, 3 * h // 4) 
            ]
            for (sx1, sy1, sx2, sy2) in sectors:
                sector_img = frame_rgb[sy1:sy2, sx1:sx2]
                if sector_img.size == 0:
                    continue
                det = run_detect(sector_img)
                if det.face_landmarks:
                    for lm_set in det.face_landmarks:
                        sh, sw = sector_img.shape[:2]
                        lms_px = np.array([[lm.x * sw, lm.y * sh] for lm in lm_set])
                        bx = int(np.min(lms_px[:, 0])) + sx1
                        by = int(np.min(lms_px[:, 1])) + sy1
                        bw = int(np.max(lms_px[:, 0])) - int(np.min(lms_px[:, 0]))
                        bh = int(np.max(lms_px[:, 1])) - int(np.min(lms_px[:, 1]))
                        if bw > 25 and bh > 25:
                            boxes.append((bx, by, bw, bh))
                    break

        if not boxes:
            gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            rects = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            for (rx, ry, rw, rh) in rects:
                aspect_ratio = rw / float(rh)
                if 0.7 < aspect_ratio < 1.3 and ry < (h * 0.8):
                    boxes.append((rx, ry, rw, rh))

        if boxes:
            boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)

        results = []
        for (bx, by, bw, bh) in boxes:
            pad_w = int(bw * 0.35)
            pad_h = int(bh * 0.35)
            nx1 = max(0, bx - pad_w)
            ny1 = max(0, by - pad_h)
            nx2 = min(w, bx + bw + pad_w)
            ny2 = min(h, by + bh + pad_h)

            face_crop_rgb = frame_rgb[ny1:ny2, nx1:nx2]
            if face_crop_rgb.size == 0:
                continue

            crop_det = run_detect(face_crop_rgb)
            if not crop_det.face_landmarks:
                continue

            face_lms = crop_det.face_landmarks[0]
            ch, cw = face_crop_rgb.shape[:2]

            landmarks_norm = np.array(
                [[lm.x, lm.y, lm.z] for lm in face_lms],
                dtype=np.float32,
            )

            landmarks_px = np.zeros((landmarks_norm.shape[0], 2), dtype=np.float32)
            landmarks_px[:, 0] = nx1 + (landmarks_norm[:, 0] * cw)
            landmarks_px[:, 1] = ny1 + (landmarks_norm[:, 1] * ch)

            bbox = (nx1, ny1, nx2 - nx1, ny2 - ny1)

            left_eye_center = (
                float(np.mean(landmarks_px[LEFT_EYE_INDICES, 0])),
                float(np.mean(landmarks_px[LEFT_EYE_INDICES, 1])),
            )
            right_eye_center = (
                float(np.mean(landmarks_px[RIGHT_EYE_INDICES, 0])),
                float(np.mean(landmarks_px[RIGHT_EYE_INDICES, 1])),
            )

            aligned_face, _ = align_face_by_eyes(
                image=frame_rgb,
                left_eye_center=left_eye_center,
                right_eye_center=right_eye_center,
                target_size=target_size,
            )

            blendshapes_dict: dict[str, float] = {}
            if crop_det.face_blendshapes and len(crop_det.face_blendshapes) > 0:
                for category in crop_det.face_blendshapes[0]:
                    blendshapes_dict[category.category_name] = float(category.score)

            results.append(
                FaceDetectionResult(
                    aligned_face=aligned_face,
                    landmarks_normalized=landmarks_norm,
                    landmarks_pixel=landmarks_px,
                    bounding_box=bbox,
                    eye_centers=(left_eye_center, right_eye_center),
                    blendshapes=blendshapes_dict,
                )
            )

        return results

    def close(self) -> None:
        if hasattr(self, "_landmarker") and self._landmarker:
            self._landmarker.close()

    def __enter__(self) -> FaceLandmarkDetector:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()