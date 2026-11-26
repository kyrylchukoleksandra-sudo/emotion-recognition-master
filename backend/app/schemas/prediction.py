"""Pydantic schemas for API request and response contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class SimilarFaceResult(BaseModel):
    """A single similar face from privacy-aware vector search (public photos or the viewer's own)."""

    id: int
    image_name: str
    emotion_label: str
    confidence: float
    distance: float
    # True if the matched photo belongs to the requesting user
    is_mine: bool = False


class EmotionPredictionResponse(BaseModel):
    """Result of emotion prediction for a single face."""

    dominant_emotion: str = Field(..., description="Emotion label with the highest probability")
    confidence: float = Field(..., description="Probability of the dominant emotion")
    probabilities: Dict[str, float] = Field(..., description="Probabilities for all classes")
    margin: float = Field(
        default=0.0,
        description="Difference between the top-1 and top-2 class probabilities. "
                    "Small values mean the model is uncertain between two emotions.",
    )
    valence: float = Field(..., description="Heuristic valence score in [-1, 1]")
    arousal: float = Field(..., description="Heuristic arousal score in [-1, 1]")
    valence_arousal_is_heuristic: bool = Field(
        default=True,
        description="Always True: valence and arousal are derived from class probabilities, not learned.",
    )
    bounding_box: List[int] = Field(..., description="Face bounding box [x, y, w, h]")
    fused_vector_dim: int = Field(..., description="Dimension of the fused feature vector")
    execution_provider: str = Field(..., description="Inference runtime provider (e.g., CPU/CUDA)")

    inference_mode: str = Field(
        default="fast",
        description="'fast' (single model) or 'accurate' (ensemble of models)",
    )
    n_models: int = Field(default=1, description="Number of models whose probabilities were averaged")
    geometry_available: bool = Field(
        default=True,
        description="False if no facial landmarks were available; the prediction then relies on the visual head only",
    )

    similar_faces: Optional[List[SimilarFaceResult]] = Field(default_factory=list)

    # Set only when the photo was saved to the user's account
    record_id: Optional[int] = Field(
        default=None, description="ID of the saved photo record (None if nothing was stored)"
    )
    is_public: Optional[bool] = Field(
        default=None, description="Visibility of the saved photo (None if nothing was stored)"
    )

    # XAI data for the frontend
    landmarks: Optional[List[List[float]]] = Field(
        default=None,
        description="Facial landmark coordinates (MediaPipe Face Mesh points); None if landmarks were not detected",
    )
    blendshapes: Optional[Dict[str, float]] = Field(
        default=None,
        description="FACS blendshape coefficients for facial muscle activation",
    )


class SimilarFeatureResult(BaseModel):
    """A single similar face record from the /search endpoint."""

    record_id: int
    image_name: str
    emotion_label: str
    confidence: float
    similarity_score: float
    created_at: datetime


class SimilaritySearchResponse(BaseModel):
    """Response wrapper for pgvector similarity search."""

    top_k: int
    results: List[SimilarFeatureResult]


class HealthCheckResponse(BaseModel):
    """Service health check response schema."""

    status: str
    service: str
    version: str