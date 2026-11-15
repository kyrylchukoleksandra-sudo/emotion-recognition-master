"""
API routes for image upload, preprocessing, landmarks extraction, batch/video processing, and emotion prediction.
Endpoints: /upload, /preprocess, /landmarks, /predict, /batch-images, /video
"""

import os
import shutil
import tempfile
from typing import List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from fastapi.responses import Response
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.db.session import get_db
from backend.app.db.models import User
from backend.app.api.auth import get_current_user  # 👈 Залежність для отримання користувача (якщо потрібна жорстка авторізація)
# Або якщо користувач може бути анонімним, створіть get_optional_current_user аналогічно.
from backend.app.ml.features.fusion import fuse_feature_vectors
from backend.app.ml.features.geometric import extract_geometric_features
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
from backend.app.schemas.prediction import EmotionPredictionResponse
from backend.app.services.prediction_service import PredictionOrchestratorService
from backend.app.ml.tracking.tracker import FaceTracker

router = APIRouter(prefix="", tags=["Predictions & Uploads"])


@router.post("/batch-images")
async def process_batch_images(
    files: List[UploadFile] = File(...),
    is_public: bool = Form(False),
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user),  # 👈 Додано отримання користувача
):
    results = []
    service = PredictionOrchestratorService(db_session=db)
    user_id = current_user.id if current_user else None

    for file in files:
        try:
            contents = await file.read()
            response, _ = service.process_image_bytes(
                image_bytes=contents,
                image_name=file.filename or "upload.jpg",
                save_to_db=True,      
                is_public=is_public,
                user_id=user_id,        # 👈 Передаємо user_id
                process_all_faces=False,
            )
            results.append(response.model_dump())
        except Exception as exc:
            db.rollback()
            results.append({"filename": file.filename, "error": str(exc)})

    return {
        "status": "success",
        "processed_count": len(files),
        "results": results,
    }


@router.post("/predict", response_model=EmotionPredictionResponse)
async def predict_emotion(
    file: UploadFile = File(...),
    is_public: bool = Form(False),
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user),  # 👈 Додано отримання користувача
):
    try:
        contents = await file.read()
        service = PredictionOrchestratorService(db_session=db)
        user_id = current_user.id if current_user else None
        
        response, _ = service.process_image_bytes(
            image_bytes=contents,
            image_name=file.filename or "upload.jpg",
            save_to_db=True,
            is_public=is_public,
            user_id=user_id,          # 👈 Передаємо user_id
            process_all_faces=False,  # Для фото обираємо одне головне обличчя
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
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


@router.post("/video")
async def process_video(
    file: UploadFile = File(...),
    mode: str = Form("multi"),
    target_face_id: int = Form(0),
    is_public: bool = Form(False),
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_current_user),  # 👈 Опціонально для відео
):
    if not file.filename or not file.filename.lower().endswith((".mp4", ".mov", ".avi")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported video format. Please upload MP4, MOV, or AVI.",
        )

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
        frame_skip = max(1, int(fps / 2))

        service = PredictionOrchestratorService(db_session=db)
        timeline = []
        emotions_count = {}
        frame_count = 0
        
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
                            center_x = x + w / 2
                            center_y = y + h / 2
                            
                            mimic_features = extract_geometric_features(
                                landmarks_norm=face_res.landmarks_normalized,
                                blendshapes=face_res.blendshapes,
                            )
                            
                            current_frame_faces.append({
                                "face_res": face_res,
                                "center": np.array([center_x, center_y]),
                                "vector": mimic_features.feature_vector,
                                "bbox": [x, y, w, h]
                            })

                    frame_assigned_faces = tracker.update(rgb_img, current_frame_faces)

                    frame_faces_data = []
                    for face_id, curr in frame_assigned_faces:
                        if mode == "single" and face_id != target_face_id:
                            continue

                        face_res = curr["face_res"]
                        preprocessed = preprocess_camera_face(face_res.aligned_face, color_order="RGB")
                        
                        prediction = service.predictor.predict(
                            face_image=preprocessed.image,
                            geom_vector=curr["vector"],
                        )

                        dom_emotion = prediction.dominant_emotion
                        emotions_count[dom_emotion] = emotions_count.get(dom_emotion, 0) + 1

                        safe_bbox = [int(v) for v in curr["bbox"]]
                        safe_probs = {str(k): float(v) for k, v in prediction.probabilities.items()} if prediction.probabilities else {}

                        frame_faces_data.append({
                            "face_id": int(face_id),
                            "dominant_emotion": str(dom_emotion),
                            "confidence": round(float(prediction.confidence), 2),
                            "valence": float(prediction.valence),
                            "arousal": float(prediction.arousal),
                            "probabilities": safe_probs,
                            "bounding_box": safe_bbox,
                        })

                    if frame_faces_data:
                        timeline.append({
                            "timestamp_sec": current_timestamp,
                            "frame_number": frame_count,
                            "faces": frame_faces_data,
                        })

                except Exception as exc:
                    print(f"Error on frame {frame_count}: {exc}")
                    continue

        cap.release()

        if not timeline:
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
            "is_public": is_public,
            "summary": {
                "total_frames_analyzed": len(timeline),
                "dominant_emotion": str(dominant_emotion),
                "emotions_distribution": {str(k): int(v) for k, v in emotions_count.items()},
            },
            "timeline": timeline,
        }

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
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


@router.post("/landmarks")
async def extract_landmarks(file: UploadFile = File(...)):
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
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


@router.post("/detect-faces")
async def detect_video_faces(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith((".mp4", ".mov", ".avi")):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported video format. Please upload MP4, MOV, or AVI.",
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
        frame_skip = max(1, int(fps))
        detected_faces_info = {}
        frame_count = 0
        
        tracker = FaceTracker(max_disappeared=45, max_distance=400)

        with FaceLandmarkDetector(model_path=settings.FACE_LANDMARKER_PATH, num_faces=10) as detector:
            while cap.isOpened() and frame_count < fps * 15: 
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
                    if faces:
                        for face_res in faces:
                            x, y, w, h = face_res.bounding_box
                            center_x = x + w / 2
                            center_y = y + h / 2
                            current_frame_faces.append({
                                "center": np.array([center_x, center_y]),
                                "bbox": [int(v) for v in face_res.bounding_box]
                            })

                    frame_assigned_faces = tracker.update(rgb_img, current_frame_faces)

                    for face_id, curr in frame_assigned_faces:
                        if face_id not in detected_faces_info:
                            detected_faces_info[face_id] = {
                                "face_id": int(face_id),
                                "sample_bbox": curr["bbox"]
                            }
                            
                except Exception:
                    continue

        cap.release()

        return {
            "status": "success",
            "available_faces": list(detected_faces_info.values())
        }

    finally:
        if os.path.exists(temp_video_path):
            os.remove(temp_video_path)