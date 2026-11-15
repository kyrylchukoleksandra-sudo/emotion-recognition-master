"""
Service layer orchestrating image preprocessing, landmark extraction,
model inference, feature fusion, and database persistence.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
from sqlalchemy.orm import Session

from backend.app.core.config import settings
from backend.app.db.repositories.feature_repository import FeatureRepository
from backend.app.ml.features.fusion import fuse_feature_vectors
from backend.app.ml.features.geometric import extract_geometric_features
from backend.app.ml.inference.predictor import EmotionPredictor
from backend.app.ml.landmarks.detector import FaceLandmarkDetector
from backend.app.ml.preprocessing.image import preprocess_camera_face
from backend.app.schemas.prediction import EmotionPredictionResponse


class PredictionOrchestratorService:
    """Orchestrates end-to-end emotion prediction and vector indexing."""

    def __init__(self, db_session: Optional[Session] = None) -> None:
        self.db = db_session
        self.predictor = EmotionPredictor(model_path=settings.MODEL_ONNX_PATH)

    def process_image_bytes(
        self,
        image_bytes: bytes,
        image_name: str = "upload.jpg",
        save_to_db: bool = True,
        is_public: bool = False,
        user_id: Optional[int] = None,
        process_all_faces: bool = False,
    ) -> Union[
        Tuple[EmotionPredictionResponse, np.ndarray],
        List[Tuple[EmotionPredictionResponse, np.ndarray]],
    ]:
        """
        Executes end-to-end emotion recognition pipeline on raw image bytes.
- Якщо process_all_faces=False: обирає одне найбільше обличчя (для фото).
- Якщо process_all_faces=True: обробляє всі знайдені обличчя на кадрі (для вебкамери/відео).
        """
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

        results = []

        for detection_res in faces_to_process:
            mimic_features = extract_geometric_features(
                landmarks_norm=detection_res.landmarks_normalized,
                blendshapes=detection_res.blendshapes,
            )

            preprocessed = preprocess_camera_face(
                detection_res.aligned_face, color_order="RGB"
            )

            prediction = self.predictor.predict(
                face_image=preprocessed.image,
                geom_vector=mimic_features.feature_vector,
            )

            fused_res = fuse_feature_vectors(
                visual_embedding=prediction.visual_embedding,
                geometric_vector=mimic_features.feature_vector,
            )

            similar_faces = []

            if self.db is not None:
                repo = FeatureRepository(self.db)

                if hasattr(repo, "search_similar_faces"):
                    similar_faces = repo.search_similar_faces(
                        fused_vector=fused_res.fused_vector,
                        top_k=5,
                        only_public=False,
                    )

                if save_to_db:
                    repo.save_feature_record(
                        image_name=image_name,
                        emotion_label=prediction.dominant_emotion,
                        fused_vector=fused_res.fused_vector,
                        confidence=prediction.confidence,
                        valence=prediction.valence,
                        arousal=prediction.arousal,
                        is_public=is_public,
                        user_id=user_id,
                        metadata_json=mimic_features.raw_metrics,
                    )

            # Безпечне приведення numpy-масиву landmarks до Python list
            landmarks_list = (
                detection_res.landmarks_normalized.tolist()
                if hasattr(detection_res.landmarks_normalized, "tolist")
                else detection_res.landmarks_normalized
            )

            response = EmotionPredictionResponse(
                dominant_emotion=prediction.dominant_emotion,
                confidence=prediction.confidence,
                probabilities=prediction.probabilities,
                valence=prediction.valence,
                arousal=prediction.arousal,
                bounding_box=list(detection_res.bounding_box),
                fused_vector_dim=fused_res.total_dim,
                execution_provider=prediction.execution_provider,
                similar_faces=similar_faces,
                # 💡 Передаємо XAI дані у відповідь API
                landmarks=landmarks_list,
                blendshapes=detection_res.blendshapes,
            )
            results.append((response, fused_res.fused_vector))

        if not process_all_faces:
            return results[0]

        return results