"""
API routes for image upload, preprocessing, landmarks extraction, batch/video processing, and emotion prediction.
Endpoints: /upload, /preprocess, /landmarks, /predict, /batch-images, /video, /detect-faces

Inference modes (form field `inference_mode`):
  - "fast":     single v4 model (one forward pass).
  - "accurate": ensemble of v4 models (about 3x slower, higher accuracy).

Storage (opt-in): a photo is stored only if `save_photo=true` and `consent_given=true`
for an authenticated user. Videos and webcam frames are never stored.

Note: /video uses `mode` for face selection ("multi" / "single") and `inference_mode` for the model mode.
"""

import logging
import os
import shutil
import tempfile
from typing import List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import Response
from sqlalchemy.orm import Session

from backend.app.api.auth import get_optional_current_user
from backend.app.core.config import settings
from backend.app.db.models import SourceType, User
from backend.app.db.session import get_db
from backend.app.ml.inference.predictor import (
    MODE_ACCURATE,
    MODE_FAST,
    VALID_MODES,
    geometry_vector_or_none,
)
from backend.app.ml.landmarks.detector import FaceLandmarkDetector
from backend.app.ml.landmarks.errors import (
    LandmarkExtractionError,
    NoFaceDetectedError,
)
from backend.app.ml.preprocessing.errors import PreprocessingError
from backend.app.ml.preprocessing.image import (
    PreprocessedFace,
    preprocess_camera_face,
    preprocess_face_crop,
)
from backend.app.ml.tracking.tracker import FaceTracker
from backend.app.schemas.prediction import EmotionPredictionResponse
from backend.app.services.prediction_service import PredictionOrchestratorService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="", tags=["Predictions & Uploads"])

# Values accepted in the `source` form field
SOURCE_VALUES = {
    "photo": SourceType.PHOTO,
    "webcam": SourceType.WEBCAM,
}

VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv")

# Sampling must be identical in /video and /detect-faces, otherwise tracker IDs do not match
VIDEO_SAMPLES_PER_SECOND = 2
DETECT_SCAN_SECONDS = 15


def _validate_inference_mode(value: str) -> str:
    if value not in VALID_MODES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown inference_mode '{value}'. Use '{MODE_FAST}' or '{MODE_ACCURATE}'.",
        )
    return value


def _save_flags_or_400(save_photo: bool, consent_given: bool) -> None:
    """Fails early, before any file is read, if saving is requested without consent."""
    if save_photo and not consent_given:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Consent is required to save photos.",
        )


@router.post("/batch-images")
async def process_batch_images(
    files: List[UploadFile] = File(...),
    is_public: bool = Form(False),
    save_photo: bool = Form(False),       # store the photos in the user's account (opt-in)
    consent_given: bool = Form(False),    # the user agreed to processing and storage
    use_tta: bool = Form(False),          # Test-Time Augmentation (default: off)
    inference_mode: str = Form(MODE_FAST),
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_current_user),
):
    """Analyzes several photos. Photos are stored only with save_photo and consent_given."""
    inference_mode = _validate_inference_mode(inference_mode)
    _save_flags_or_400(save_photo, consent_given)

    results = []
    service = PredictionOrchestratorService(db_session=db)
    owner_id = current_user.id if current_user else None

    for file in files:
        try:
            contents = await file.read()
            response, _ = service.process_image_bytes(
                image_bytes=contents,
                image_name=file.filename or "upload.jpg",
                source_type=SourceType.PHOTO,
                owner_id=owner_id,
                is_public=is_public,
                process_all_faces=False,
                use_tta=use_tta,
                inference_mode=inference_mode,
                save_photo=save_photo,
                consent_given=consent_given,
            )
            results.append(response.model_dump())
        except Exception as exc:
            db.rollback()
            logger.warning("Failed to process batch image '%s': %s", file.filename, exc)
            results.append({"filename": file.filename, "error": str(exc)})

    return {
        "status": "success",
        "processed_count": len(files),
        "saved_count": sum(1 for r in results if r.get("record_id") is not None),
        "inference_mode": inference_mode,
        "results": results,
    }


@router.post("/predict", response_model=EmotionPredictionResponse)
async def predict_emotion(
    file: UploadFile = File(...),
    source: str = Form("photo"),          # "photo" (upload) or "webcam" (live frame, never stored)
    is_public: bool = Form(False),
    save_photo: bool = Form(False),       # store the photo in the user's account (opt-in)
    consent_given: bool = Form(False),    # the user agreed to processing and storage
    use_tta: bool = Form(False),          # Test-Time Augmentation (default: off)
    inference_mode: str = Form(MODE_FAST),
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_current_user),
):
    source_type = SOURCE_VALUES.get(source)
    if source_type is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unknown source '{source}'. Use 'photo' or 'webcam'.",
        )
    inference_mode = _validate_inference_mode(inference_mode)
    _save_flags_or_400(save_photo, consent_given)

    try:
        contents = await file.read()
        service = PredictionOrchestratorService(db_session=db)
        owner_id = current_user.id if current_user else None

        response, _ = service.process_image_bytes(
            image_bytes=contents,
            image_name=file.filename or "upload.jpg",
            source_type=source_type,
            owner_id=owner_id,
            is_public=is_public,
            process_all_faces=False,
            use_tta=use_tta,
            inference_mode=inference_mode,
            save_photo=save_photo,
            consent_given=consent_given,
        )
        return response
    except (NoFaceDetectedError, LandmarkExtractionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Face detection failed: {str(exc)}",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error in /predict for file '%s'", file.filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


@router.post("/video")
async def process_video(
    file: UploadFile = File(...),
    mode: str = Form("multi"),            # face selection: "multi" (all faces) or "single" (target_face_id)
    target_face_id: int = Form(0),
    use_tta: bool = Form(False),          # Test-Time Augmentation (default: off)
    inference_mode: str = Form(MODE_FAST),
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_current_user),
):
    """Frame-by-frame analysis. Videos are never stored."""
    if mode not in ("multi", "single"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="mode must be 'multi' or 'single'.",
        )
    if not file.filename or not file.filename.lower().endswith(VIDEO_EXTENSIONS):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported video format. Please upload MP4, MOV, AVI, or MKV.",
        )
    inference_mode = _validate_inference_mode(inference_mode)

    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as temp_file:
        shutil.copyfileobj(file.file, temp_file)
        temp_video_path = temp_file.name

    try:
        cap = cv2.VideoCapture(temp_video_path)
        if not cap.isOpened():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not open video file for processing.",
            )

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_skip = max(1, int(fps / VIDEO_SAMPLES_PER_SECOND))

        service = PredictionOrchestratorService(db_session=db)
        timeline = []
        emotions_count: dict = {}
        frame_count = 0
        faces_total = 0
        faces_with_geometry = 0
        frames_failed = 0
        last_error: Optional[str] = None

        tracker = FaceTracker(max_disappeared=45, max_distance=400)

        with FaceLandmarkDetector(model_path=settings.FACE_LANDMARKER_PATH, num_faces=10) as detector:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                if frame_count % frame_skip != 0:
                    continue

                current_timestamp = round(frame_count / fps, 2)
                rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                try:
                    faces = detector.process_frame_multi(rgb_img, target_size=(224, 224))

                    current_frame_faces = []
                    if faces:
                        for face_res in faces:
                            x, y, w, h = face_res.bounding_box
                            # None if landmarks are unavailable; the model then uses its visual head
                            geom_vec = geometry_vector_or_none(
                                face_res.landmarks_normalized, face_res.blendshapes
                            )
                            current_frame_faces.append({
                                "face_res": face_res,
                                "center": np.array([x + w / 2, y + h / 2]),
                                "vector": geom_vec,
                                "bbox": [x, y, w, h],
                            })

                    frame_assigned_faces = tracker.update(rgb_img, current_frame_faces)

                    frame_faces_data = []
                    for face_id, curr in frame_assigned_faces:
                        if mode == "single" and face_id != target_face_id:
                            continue

                        preprocessed = preprocess_camera_face(curr["face_res"].aligned_face, color_order="RGB")
                        prediction = service.predictor.predict(
                            face_image=preprocessed.image,
                            geom_vector=curr["vector"],
                            use_tta=use_tta,
                            mode=inference_mode,
                        )

                        faces_total += 1
                        if prediction.geometry_available:
                            faces_with_geometry += 1

                        dom_emotion = prediction.dominant_emotion
                        emotions_count[dom_emotion] = emotions_count.get(dom_emotion, 0) + 1

                        frame_faces_data.append({
                            "face_id": int(face_id),
                            "dominant_emotion": str(dom_emotion),
                            "confidence": round(float(prediction.confidence), 2),
                            "margin": round(float(prediction.margin), 2),
                            "valence": float(prediction.valence),
                            "arousal": float(prediction.arousal),
                            "valence_arousal_is_heuristic": True,
                            "geometry_available": bool(prediction.geometry_available),
                            "probabilities": {str(k): float(v) for k, v in prediction.probabilities.items()},
                            "bounding_box": [int(v) for v in curr["bbox"]],
                        })

                    if frame_faces_data:
                        timeline.append({
                            "timestamp_sec": current_timestamp,
                            "frame_number": frame_count,
                            "faces": frame_faces_data,
                        })

                except Exception as exc:
                    # A failing frame should not stop the video, but it must be visible in the response
                    frames_failed += 1
                    last_error = str(exc)
                    logger.warning("Error on frame %d in video '%s': %s", frame_count, file.filename, exc)

        cap.release()

        if not timeline:
            if frames_failed > 0:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Analysis failed on {frames_failed} frame(s). Last error: {last_error}",
                )
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No matching faces detected in the provided video for this target ID.",
            )

        dominant_emotion = max(emotions_count, key=emotions_count.get) if emotions_count else "neutral"

        return {
            "status": "success",
            "video_name": file.filename,
            "mode": mode,
            "target_face_id": int(target_face_id),
            "use_tta": use_tta,
            "inference_mode": inference_mode,
            "summary": {
                "total_frames_analyzed": len(timeline),
                "frames_failed": frames_failed,
                "dominant_emotion": str(dominant_emotion),
                "emotions_distribution": {str(k): int(v) for k, v in emotions_count.items()},
                "faces_analyzed": faces_total,
                "faces_with_geometry": faces_with_geometry,
            },
            "timeline": timeline,
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error in /video for file '%s'", file.filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    finally:
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)


@router.post("/upload")
async def upload_image(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is not a valid image.",
        )
    contents = await file.read()
    return {"filename": file.filename, "size_bytes": len(contents), "status": "validated"}


@router.post("/preprocess")
async def preprocess_image(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        bgr_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if bgr_img is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid image encoding.",
            )

        preprocessed: PreprocessedFace = preprocess_face_crop(bgr_img, color_order="BGR")
        out_img = preprocessed.image.astype(np.uint8)

        success, encoded_img = cv2.imencode(".jpg", cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR))
        if not success:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Failed to encode preprocessed image.",
            )

        return Response(content=encoded_img.tobytes(), media_type="image/jpeg")

    except (NoFaceDetectedError, LandmarkExtractionError, PreprocessingError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Preprocessing failed: {str(exc)}",
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error in /preprocess for file '%s'", file.filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


@router.post("/landmarks")
async def extract_landmarks(file: UploadFile = File(...)):
    """Diagnostic endpoint: returns landmark counts only (no coordinates)."""
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        bgr_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if bgr_img is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not decode image content.",
            )

        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

        with FaceLandmarkDetector() as detector:
            detection_res = detector.process_frame(rgb_img)

        return {
            "landmarks_count": len(detection_res.landmarks_normalized),
            "bounding_box": [int(v) for v in detection_res.bounding_box],
            "blendshapes_count": len(detection_res.blendshapes),
        }
    except (NoFaceDetectedError, LandmarkExtractionError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Face detection failed: {str(exc)}",
        ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error in /landmarks for file '%s'", file.filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


@router.post("/detect-faces")
async def detect_video_faces(file: UploadFile = File(...)):
    """Lists face IDs found in the first seconds of a video. Uses the same sampling and tracker as /video."""
    if not file.filename or not file.filename.lower().endswith(VIDEO_EXTENSIONS):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported video format. Please upload MP4, MOV, AVI, or MKV.",
        )

    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename)[1]) as temp_file:
        shutil.copyfileobj(file.file, temp_file)
        temp_video_path = temp_file.name

    try:
        cap = cv2.VideoCapture(temp_video_path)
        if not cap.isOpened():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not open video file.",
            )

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        # Same sampling as /video, so that the tracker assigns the same IDs
        frame_skip = max(1, int(fps / VIDEO_SAMPLES_PER_SECOND))
        scan_limit = fps * DETECT_SCAN_SECONDS

        detected_faces_info: dict = {}
        frame_count = 0
        tracker = FaceTracker(max_disappeared=45, max_distance=400)

        with FaceLandmarkDetector(model_path=settings.FACE_LANDMARKER_PATH, num_faces=10) as detector:
            while cap.isOpened() and frame_count < scan_limit:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                if frame_count % frame_skip != 0:
                    continue

                rgb_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                try:
                    faces = detector.process_frame_multi(rgb_img, target_size=(224, 224))

                    current_frame_faces = []
                    for face_res in faces or []:
                        x, y, w, h = face_res.bounding_box
                        current_frame_faces.append({
                            "center": np.array([x + w / 2, y + h / 2]),
                            "bbox": [int(v) for v in face_res.bounding_box],
                        })

                    frame_assigned_faces = tracker.update(rgb_img, current_frame_faces)

                    for face_id, curr in frame_assigned_faces:
                        if face_id not in detected_faces_info:
                            detected_faces_info[face_id] = {
                                "face_id": int(face_id),
                                "sample_bbox": curr["bbox"],
                            }

                except Exception as exc:
                    logger.warning("Error detecting faces on frame %d in '%s': %s", frame_count, file.filename, exc)

        cap.release()

        return {
            "status": "success",
            "scanned_seconds": DETECT_SCAN_SECONDS,
            "available_faces": list(detected_faces_info.values()),
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error in /detect-faces for file '%s'", file.filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    finally:
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)