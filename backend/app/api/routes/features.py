"""
API routes for facial feature calculation, storage, and privacy-aware pgvector similarity search.
Endpoints: /features, /save_features, /search
"""

import logging
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy.orm import Session

from backend.app.api.auth import get_current_user, get_optional_current_user
from backend.app.db.models import SourceType, User
from backend.app.db.repositories.feature_repository import FeatureRepository
from backend.app.db.session import get_db
from backend.app.ml.landmarks.errors import LandmarkExtractionError, NoFaceDetectedError
from backend.app.services.prediction_service import PredictionOrchestratorService

logger = logging.getLogger(__name__)

router = APIRouter()


def _face_error(exc: Exception) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=f"Face detection failed: {str(exc)}",
    )


@router.post("/features")
async def extract_features(file: UploadFile = File(...)):
    """/features: computes the fused feature vector. Nothing is stored and no search is run."""
    try:
        contents = await file.read()
        service = PredictionOrchestratorService()
        # WEBCAM source = "analyze only": no storage, no similarity search
        _, fused_vector = service.process_image_bytes(
            image_bytes=contents,
            image_name=file.filename or "upload.jpg",
            source_type=SourceType.WEBCAM,
        )
        return {
            "fused_vector_dim": len(fused_vector),
            "fused_vector": fused_vector.tolist(),
        }
    except (NoFaceDetectedError, LandmarkExtractionError) as exc:
        raise _face_error(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error in /features for file '%s'", file.filename)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/save_features")
async def save_features(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """/save_features: stores the photo as a PRIVATE record of the logged-in user (same as /predict)."""
    try:
        contents = await file.read()
        service = PredictionOrchestratorService(db_session=db)
        response, fused_vector = service.process_image_bytes(
            image_bytes=contents,
            image_name=file.filename or "save_item.jpg",
            source_type=SourceType.PHOTO,
            owner_id=current_user.id,
            is_public=False,
        )
        return {
            "status": "saved",
            "record_id": response.record_id,
            "emotion_label": response.dominant_emotion,
            "vector_dim": len(fused_vector),
        }
    except (NoFaceDetectedError, LandmarkExtractionError) as exc:
        raise _face_error(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error in /save_features for file '%s'", file.filename)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/search")
async def search_similar_features(
    file: UploadFile = File(...),
    top_k: int = Query(default=5, ge=1, le=20),
    filter_emotion: Optional[str] = Query(default=None),
    db: Session = Depends(get_db),
    current_user: Optional[User] = Depends(get_optional_current_user),
):
    """
    /search: nearest-neighbor search (cosine) over public photos and the user's own photos.
    The query image is not stored. Other users' private photos are never returned.
    """
    try:
        contents = await file.read()
        service = PredictionOrchestratorService(db_session=db)
        # WEBCAM source = "analyze only": we only need the vector, the search is done below
        _, fused_vector = service.process_image_bytes(
            image_bytes=contents,
            image_name=file.filename or "search.jpg",
            source_type=SourceType.WEBCAM,
        )

        repo = FeatureRepository(db)
        viewer_id = current_user.id if current_user else None
        matches = repo.search_similar_faces(
            fused_vector=fused_vector,
            top_k=top_k,
            viewer_id=viewer_id,
            filter_emotion=filter_emotion,
        )

        return {
            "top_k": top_k,
            "results": [
                {
                    "record_id": m["id"],
                    "image_name": m["image_name"],
                    "emotion_label": m["emotion_label"],
                    "confidence": m["confidence"],
                    "similarity_score": 1.0 - m["distance"],
                    "is_mine": m["is_mine"],
                }
                for m in matches
            ],
        }
    except (NoFaceDetectedError, LandmarkExtractionError) as exc:
        raise _face_error(exc) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Unexpected error in /search for file '%s'", file.filename)
        raise HTTPException(status_code=500, detail=str(exc)) from exc