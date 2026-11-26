"""
Service layer orchestrating image preprocessing, landmark extraction,
model inference, feature fusion, file storage, and database persistence.

Storage rules:
  - PHOTO from an authenticated user: original image saved to disk, record saved (private by default).
  - PHOTO without a user: nothing saved.
  - WEBCAM: nothing saved, no similarity search.
Only photos can be public.

Geometry: if landmarks are unavailable, the model runs on its visual head (geometry_available=False).
The fused vector used for similarity search then contains a zero geometric part.
"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.db.models import SourceType
from backend.app.db.repositories.feature_repository import FeatureRepository
from backend.app.ml.features.fusion import fuse_feature_vectors
from backend.app.ml.features.geometric import GEOMETRIC_VECTOR_DIM
from backend.app.ml.inference.predictor import (
    MODE_FAST,
    VALID_MODES,
    EmotionPredictor,
    geometry_vector_or_none,
)
from backend.app.ml.landmarks.detector import FaceLandmarkDetector
from backend.app.ml.preprocessing.image import preprocess_camera_face
from backend.app.schemas.prediction import EmotionPredictionResponse

PROJECT_ROOT = Path(__file__).resolve().parents[3]
# Move this to settings (config.py) later; the env variable overrides the default
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", PROJECT_ROOT / "storage" / "uploads"))


def _store_original_image(image_bytes: bytes, owner_id: int, image_name: str) -> Path:
    """Writes the original uploaded image to disk under a per-owner folder. Returns the file path."""
    suffix = Path(image_name).suffix.lower() or ".jpg"
    owner_dir = UPLOAD_DIR / str(owner_id)
    owner_dir.mkdir(parents=True, exist_ok=True)
    path = owner_dir / f"{uuid.uuid4().hex}{suffix}"
    path.write_bytes(image_bytes)
    return path


class PredictionOrchestratorService:
    """Orchestrates end-to-end emotion prediction, storage, and similarity search."""

    def __init__(self, db_session: Optional[Session] = None) -> None:
        self.db = db_session
        self.predictor = EmotionPredictor(model_path=settings.MODEL_ONNX_PATH)

    def process_image_bytes(
        self,
        image_bytes: bytes,
        image_name: str = "upload.jpg",
        source_type: SourceType = SourceType.PHOTO,
        owner_id: Optional[int] = None,
        is_public: bool = False,
        process_all_faces: bool = False,
        use_tta: bool = False,
        inference_mode: str = MODE_FAST,
    ) -> Union[
        Tuple[EmotionPredictionResponse, np.ndarray],
        List[Tuple[EmotionPredictionResponse, np.ndarray]],
    ]:
        """
        Executes the end-to-end emotion recognition pipeline on raw image bytes.

        - source_type: PHOTO (uploads) or WEBCAM (live frames). Controls storage and search.
        - owner_id: authenticated user id, or None for anonymous requests.
        - is_public: only allowed for photos; makes a saved photo visible to similarity search.
        - process_all_faces: False = one largest face (photos), True = all faces (webcam).
        - use_tta: average original and mirrored frame predictions (default off).
        - inference_mode: "fast" (single model) or "accurate" (ensemble of models).
        """
        if is_public and source_type != SourceType.PHOTO:
            raise ValueError("Only photos can be made public.")
        if inference_mode not in VALID_MODES:
            raise ValueError(f"Unknown inference_mode '{inference_mode}'.")

        nparr = np.frombuffer(image_bytes, np.uint8)
        bgr_img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if bgr_img is None:
            raise ValueError("Could not decode image bytes.")
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

        max_faces_to_detect = 10 if process_all_faces else 1

        with FaceLandmarkDetector(
            model_path=settings.FACE_LANDMARKER_PATH, num_faces=max_faces_to_detect
        ) as detector:
            faces = detector.process_frame_multi(rgb_img, target_size=(224, 224))

            if not faces:
                raise ValueError("No valid face detected in the frame.")

            if not process_all_faces:
                detection_res = max(
                    faces, key=lambda f: f.bounding_box[2] * f.bounding_box[3]
                )
                faces_to_process = [detection_res]
            else:
                faces_to_process = faces

        is_photo = source_type == SourceType.PHOTO
        repo = FeatureRepository(self.db) if self.db is not None else None
        should_store = is_photo and repo is not None and owner_id is not None

        stored_path: Optional[Path] = None
        if should_store:
            stored_path = _store_original_image(image_bytes, owner_id, image_name)

        results = []
        try:
            for detection_res in faces_to_process:
                # None when landmarks are missing or degenerate
                geom_vec = geometry_vector_or_none(
                    detection_res.landmarks_normalized, detection_res.blendshapes
                )
                geometry_available = geom_vec is not None
                raw_metrics: dict = {}
                if geometry_available:
                    from backend.app.ml.features.geometric import extract_geometric_features
                    raw_metrics = extract_geometric_features(
                        landmarks_norm=detection_res.landmarks_normalized,
                        blendshapes=detection_res.blendshapes,
                    ).raw_metrics

                # Fusion needs a vector even without geometry: use zeros of the same size
                fusion_geom = geom_vec if geometry_available else np.zeros(GEOMETRIC_VECTOR_DIM, dtype=np.float32)

                preprocessed = preprocess_camera_face(
                    detection_res.aligned_face, color_order="RGB"
                )

                prediction = self.predictor.predict(
                    face_image=preprocessed.image,
                    geom_vector=geom_vec,
                    use_tta=use_tta,
                    mode=inference_mode,
                )

                fused_res = fuse_feature_vectors(
                    visual_embedding=prediction.visual_embedding,
                    geometric_vector=fusion_geom,
                )

                # Search BEFORE saving, so the uploaded photo does not match itself
                similar_faces = []
                if repo is not None and is_photo:
                    similar_faces = repo.search_similar_faces(
                        fused_vector=fused_res.fused_vector,
                        top_k=5,
                        viewer_id=owner_id,
                    )

                record_id: Optional[int] = None
                if should_store:
                    record = repo.save_feature_record(
                        image_name=image_name,
                        emotion_label=prediction.dominant_emotion,
                        fused_vector=fused_res.fused_vector,
                        source_type=SourceType.PHOTO,
                        owner_id=owner_id,
                        image_path=str(stored_path),
                        confidence=prediction.confidence,
                        valence=prediction.valence,
                        arousal=prediction.arousal,
                        is_public=is_public,
                        metadata_json={
                            **raw_metrics,
                            "geometry_available": geometry_available,
                            "inference_mode": prediction.mode,
                            "n_models": prediction.n_models,
                            "tta": prediction.tta,
                            "margin": prediction.margin,
                        },
                    )
                    record_id = record.id

                landmarks_list = None
                if geometry_available:
                    lm = detection_res.landmarks_normalized
                    landmarks_list = lm.tolist() if hasattr(lm, "tolist") else lm

                response = EmotionPredictionResponse(
                    dominant_emotion=prediction.dominant_emotion,
                    confidence=prediction.confidence,
                    probabilities=prediction.probabilities,
                    margin=prediction.margin,
                    valence=prediction.valence,
                    arousal=prediction.arousal,
                    valence_arousal_is_heuristic=True,
                    bounding_box=list(detection_res.bounding_box),
                    fused_vector_dim=fused_res.total_dim,
                    execution_provider=prediction.execution_provider,
                    inference_mode=prediction.mode,
                    n_models=prediction.n_models,
                    geometry_available=geometry_available,
                    similar_faces=similar_faces,
                    landmarks=landmarks_list,
                    blendshapes=detection_res.blendshapes if geometry_available else None,
                    record_id=record_id,
                    is_public=is_public if record_id is not None else None,
                )
                results.append((response, fused_res.fused_vector))

        except Exception:
            # Do not leave an orphan file if the record was not stored
            if repo is not None:
                repo.db.rollback()
            if stored_path is not None and stored_path.exists():
                stored_path.unlink()
            raise

        if not process_all_faces:
            return results[0]

        return results