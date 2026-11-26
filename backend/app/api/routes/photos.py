"""
Photo management: list own photos, serve image files with access control,
change visibility (public/private), delete.

Access rules:
  - Own photos: visible to the owner only.
  - Other users' photos: visible only when public. Each such view is written to the audit log.
  - Private photos of other users return 404, so their existence is not revealed.
"""

import logging
import mimetypes
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.app.api.auth import get_current_user
from backend.app.db.models import FacialFeatureRecord, User
from backend.app.db.repositories.feature_repository import FeatureRepository
from backend.app.db.session import get_db
from backend.app.services.prediction_service import UPLOAD_DIR

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/photos", tags=["Photos"])


class VisibilityRequest(BaseModel):
    is_public: bool


def _to_dto(r: FacialFeatureRecord) -> dict:
    return {
        "id": r.id,
        "image_name": r.image_name,
        "emotion_label": r.emotion_label,
        "confidence": float(r.confidence),
        "is_public": r.is_public,
        "has_image": r.image_path is not None,
        "created_at": r.created_at.isoformat() if r.created_at else None,
    }


def _safe_upload_path(path_str: Optional[str]) -> Optional[Path]:
    """Returns the resolved path only if it is an existing file inside the upload directory."""
    if not path_str:
        return None
    path = Path(path_str).resolve()
    if not path.is_relative_to(UPLOAD_DIR.resolve()) or not path.is_file():
        return None
    return path


def _remove_file(path_str: Optional[str]) -> None:
    """Removes a stored image after its database row was deleted. Missing files are not an error."""
    path = _safe_upload_path(path_str)
    if path is None:
        return
    try:
        path.unlink()
    except OSError as exc:
        logger.warning("Could not remove image file %s: %s", path, exc)


@router.get("")
def list_my_photos(
    limit: int = Query(50, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    repo = FeatureRepository(db)
    return {"items": [_to_dto(r) for r in repo.list_user_photos(user.id, limit, offset)]}


@router.get("/{photo_id}/image")
def get_photo_image(
    photo_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Returns the image if it is the user's own photo or a public photo."""
    repo = FeatureRepository(db)
    record = repo.get_photo_for_viewer(photo_id, user.id)
    path = _safe_upload_path(record.image_path) if record is not None else None
    if path is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Photo not found")

    if record.owner_id != user.id:
        repo.log_audit(user.id, "photo.view_public", str(photo_id))

    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    # no-cache: the browser revalidates each time, so a photo made private stops showing at once
    return FileResponse(path, media_type=media_type, headers={"Cache-Control": "private, no-cache"})


@router.patch("/{photo_id}/visibility")
def set_visibility(
    photo_id: int,
    body: VisibilityRequest,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    repo = FeatureRepository(db)
    try:
        record = repo.set_photo_visibility(photo_id, user.id, body.is_public)
    except PermissionError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Photo not found")
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    return _to_dto(record)


@router.delete("/{photo_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_photo(
    photo_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Deletes the photo row, its feature vector, and the image file. The repository writes the audit entry."""
    repo = FeatureRepository(db)
    try:
        path = repo.delete_photo(photo_id, user.id)
    except PermissionError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Photo not found")

    # The row is already gone. The file is removed only after the commit.
    _remove_file(path)
    return Response(status_code=status.HTTP_204_NO_CONTENT)