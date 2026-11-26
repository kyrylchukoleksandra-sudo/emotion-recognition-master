"""
Emotion predictor using trained ONNX Runtime classifiers (v4).

Modes:
  - "fast":     single model (settings.MODEL_ONNX_PATH), one forward pass.
  - "accurate": ensemble of models (settings.ENSEMBLE_ONNX_PATHS), averaged softmax.
                About 3x slower; 78.16% on the independent test set (3 x v4, seeds 41-43).

Geometry availability: a zero geometric vector means the landmark detector failed.
The v4 model detects this itself (flag m = 1[||g||_1 > 0]) and switches to its auxiliary
visual head, so no special branch is needed here; we only report the flag.

Visual embedding: always taken from the PRIMARY model (settings.MODEL_ONNX_PATH) in both
modes, so the fused vectors stored in the database live in one embedding space.

Optional TTA: average of softmax probabilities for the original and the mirrored frame
(geometric vector mirrored with the same permutation used in training). Off by default.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import onnxruntime as ort

from backend.app.core.config import settings
from backend.app.ml.features.geometric import (
    CANONICAL_BLENDSHAPE_KEYS,
    GEOMETRIC_METRIC_NAMES,
    GEOMETRIC_VECTOR_DIM,
)

MODE_FAST = "fast"
MODE_ACCURATE = "accurate"
VALID_MODES = (MODE_FAST, MODE_ACCURATE)

from backend.app.ml.features.errors import InvalidLandmarksError, ZeroDistanceError
from backend.app.ml.features.geometric import extract_geometric_features


def geometry_vector_or_none(landmarks_norm, blendshapes) -> Optional[np.ndarray]:
    """Geometric vector, or None if landmarks are missing or degenerate (model then uses its visual head)."""
    if landmarks_norm is None:
        return None
    arr = np.asarray(landmarks_norm)
    if arr.size == 0:
        return None
    try:
        return extract_geometric_features(landmarks_norm=arr, blendshapes=blendshapes or {}).feature_vector
    except (InvalidLandmarksError, ZeroDistanceError):
        return None
    
def _mirror_feature_name(name: str) -> str:
    """Name of the mirrored feature (same logic as in the training script)."""
    if name.startswith("left_"):
        return "right_" + name[len("left_"):]
    if name.startswith("right_"):
        return "left_" + name[len("right_"):]
    if "Left" in name:
        return name.replace("Left", "Right")
    if "Right" in name:
        return name.replace("Right", "Left")
    return name


def _build_flip_permutation() -> np.ndarray:
    """Index permutation that mirrors the geometric vector horizontally."""
    all_names = list(GEOMETRIC_METRIC_NAMES) + [f"facs_{k}" for k in CANONICAL_BLENDSHAPE_KEYS]
    assert len(all_names) == GEOMETRIC_VECTOR_DIM
    name_to_idx = {n: i for i, n in enumerate(all_names)}
    perm = np.arange(GEOMETRIC_VECTOR_DIM)
    for i, name in enumerate(all_names):
        mirrored = _mirror_feature_name(name)
        if mirrored in name_to_idx:
            perm[i] = name_to_idx[mirrored]
    return perm


GEOM_FLIP_PERMUTATION = _build_flip_permutation()


def missing_geometry_vector() -> np.ndarray:
    """Zero vector that signals 'landmarks unavailable' to the v4 model."""
    return np.zeros(GEOMETRIC_VECTOR_DIM, dtype=np.float32)


@dataclass
class PredictionResult:
    """Output predictions and internal embeddings."""

    dominant_emotion: str
    confidence: float
    probabilities: Dict[str, float]
    valence: float
    arousal: float
    visual_embedding: np.ndarray  # 960-d embedding from the PRIMARY model (original frame)
    logits: np.ndarray            # logits of the primary model (original frame)
    execution_provider: str = "ONNXExecutionProvider"
    geometry_available: bool = True
    mode: str = MODE_FAST
    n_models: int = 1
    tta: bool = False
    valence_arousal_is_heuristic: bool = True
    # Margin between the top-1 and top-2 class probabilities (used for the "low confidence" flag)
    margin: float = 0.0


class EmotionPredictor:
    """Predicts emotions from a preprocessed face image and a geometric vector using ONNX Runtime."""

    # 7 basic emotion classes (same order as in the training dataset)
    EMOTIONS: List[str] = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

    def __init__(
        self,
        model_path: Optional[Path | str] = None,
        use_tta: bool = False,
        ensemble_paths: Optional[Sequence[Path | str]] = None,
        default_mode: str = MODE_FAST,
    ) -> None:
        primary = Path(model_path) if model_path else Path(settings.MODEL_ONNX_PATH)
        if not primary.is_file():
            raise FileNotFoundError(f"ONNX classifier model not found at {primary}")

        if ensemble_paths is None:
            ensemble_paths = getattr(settings, "ENSEMBLE_ONNX_PATHS", []) or []
        ensemble = [Path(p) for p in ensemble_paths]
        missing = [str(p) for p in ensemble if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Ensemble model(s) not found: {missing}")

        if default_mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {default_mode!r}; expected one of {VALID_MODES}.")

        # Primary model always comes first: its embedding is the one stored in the database.
        self._fast_sessions: List[ort.InferenceSession] = [ort.InferenceSession(str(primary))]
        extra = [p for p in ensemble if p.resolve() != primary.resolve()]
        self._accurate_sessions: List[ort.InferenceSession] = self._fast_sessions + [
            ort.InferenceSession(str(p)) for p in extra
        ]

        # Backward compatibility with code that used predictor.session
        self.session = self._fast_sessions[0]
        self.execution_provider = self.session.get_providers()[0]
        self.use_tta = use_tta
        self.default_mode = default_mode

    @property
    def accurate_available(self) -> bool:
        """True if the ensemble mode has more than one model."""
        return len(self._accurate_sessions) > 1

    @classmethod
    def _image_to_tensor(cls, face_image: np.ndarray) -> np.ndarray:
        """HWC image -> normalized NCHW float32 tensor of shape (1, 3, H, W)."""
        img_np = face_image.astype(np.float32)
        if img_np.max() > 1.0:
            img_np = img_np / 255.0
        img_np = (img_np - cls.IMAGENET_MEAN) / cls.IMAGENET_STD
        return np.expand_dims(np.transpose(img_np, (2, 0, 1)), axis=0).astype(np.float32)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    @staticmethod
    def _run(session: ort.InferenceSession, batch_img: np.ndarray, batch_geom: np.ndarray):
        logits, visual = session.run(
            ["logits", "visual_embedding"],
            {"input_image": batch_img, "input_geom_vector": batch_geom},
        )
        return logits, visual

    def predict(
        self,
        face_image: np.ndarray,
        geom_vector: Optional[np.ndarray],
        use_tta: Optional[bool] = None,
        mode: Optional[str] = None,
    ) -> PredictionResult:
        """
        Runs emotion prediction.

        Args:
            face_image: RGB uint8 or float32 face crop of shape (224, 224, 3).
            geom_vector: geometric vector of shape (61,) or (1, 61). None or a zero vector
                         means the landmark detector failed (model switches to its visual head).
            use_tta: average original and mirrored frame. None = constructor default.
            mode: "fast" or "accurate". None = constructor default.

        Returns:
            PredictionResult with probabilities, embedding and metadata.
        """
        if use_tta is None:
            use_tta = self.use_tta
        if mode is None:
            mode = self.default_mode
        if mode not in VALID_MODES:
            raise ValueError(f"Unknown mode {mode!r}; expected one of {VALID_MODES}.")
        sessions = self._accurate_sessions if mode == MODE_ACCURATE else self._fast_sessions

        img = np.asarray(face_image)
        if geom_vector is None:
            geom = missing_geometry_vector()
        else:
            geom = np.asarray(geom_vector, dtype=np.float32).reshape(-1)
        if geom.shape[0] != GEOMETRIC_VECTOR_DIM:
            raise ValueError(
                f"Geometric vector must have {GEOMETRIC_VECTOR_DIM} elements, got {geom.shape[0]}."
            )
        if not np.all(np.isfinite(geom)):
            raise ValueError("Geometric vector contains NaN or Inf values.")

        geometry_available = bool(np.any(geom != 0.0))

        img_tensor = self._image_to_tensor(img)
        geom_tensor = geom.reshape(1, -1)

        if use_tta:
            img_flip_tensor = self._image_to_tensor(img[:, ::-1, ...])
            geom_flip_tensor = geom[GEOM_FLIP_PERMUTATION].reshape(1, -1)
            batch_img = np.concatenate([img_tensor, img_flip_tensor], axis=0)
            batch_geom = np.concatenate([geom_tensor, geom_flip_tensor], axis=0)
        else:
            batch_img = img_tensor
            batch_geom = geom_tensor

        prob_list = []
        primary_logits = None
        primary_visual = None
        for idx, session in enumerate(sessions):
            logits_all, visual_all = self._run(session, batch_img, batch_geom)
            probs_all = self._softmax(logits_all)
            # Probabilities of the original frame and (if TTA) its mirror, averaged
            prob_list.append(probs_all.mean(axis=0) if use_tta else probs_all[0])
            if idx == 0:
                primary_logits = logits_all[0]
                primary_visual = visual_all[0]

        # Ensemble: average probabilities over models (single model = identity)
        probs = np.mean(np.stack(prob_list, axis=0), axis=0)
        probs = probs / probs.sum()

        probabilities_dict = {emotion: float(p) for emotion, p in zip(self.EMOTIONS, probs)}

        dominant_idx = int(np.argmax(probs))
        dominant_emotion = self.EMOTIONS[dominant_idx]
        confidence = float(probs[dominant_idx])
        top2 = np.sort(probs)[-2:]
        margin = float(top2[1] - top2[0])

        # Heuristic valence/arousal from class probabilities (NOT learned; flagged in the response)
        valence = float(probs[3] - (probs[0] + probs[2] + probs[4]))  # happy - (angry+fear+sad)
        arousal = float((probs[0] + probs[2] + probs[5]) - probs[6])  # (angry+fear+surprise) - neutral

        return PredictionResult(
            dominant_emotion=dominant_emotion,
            confidence=confidence,
            probabilities=probabilities_dict,
            valence=float(np.clip(valence, -1.0, 1.0)),
            arousal=float(np.clip(arousal, -1.0, 1.0)),
            visual_embedding=primary_visual,
            logits=primary_logits,
            execution_provider=self.execution_provider,
            geometry_available=geometry_available,
            mode=mode if len(sessions) > 1 or mode == MODE_FAST else MODE_ACCURATE,
            n_models=len(sessions),
            tta=bool(use_tta),
            valence_arousal_is_heuristic=True,
            margin=margin,
        )