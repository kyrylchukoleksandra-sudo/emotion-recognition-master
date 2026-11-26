"""Repository for feature persistence, privacy-aware similarity search, photo management, and audit logging.

Privacy rules implemented here:
  - A stored photo must carry a consent timestamp (metadata_json["consent_at"]).
  - Similarity search never returns private photos of other users, and never reveals
    the file name of another user's photo.
  - Deleting a photo removes the row, including its feature vector. The caller removes the file
    from disk after the commit.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from backend.app.db.models import AuditLog, FacialFeatureRecord, SourceType

# Key written by PredictionOrchestratorService when a photo is stored with consent
CONSENT_KEY = "consent_at"


class FeatureRepository:
    """Saving, searching, and managing emotion feature records with privacy rules."""

    def __init__(self, db_session: Session) -> None:
        self.db = db_session

    # ------------------------------------------------------------------
    # Audit
    # ------------------------------------------------------------------
    def _add_audit(self, actor_id: Optional[int], action: str, target_id: Optional[str] = None) -> None:
        """Adds an audit entry to the current transaction. The caller commits."""
        self.db.add(AuditLog(actor_id=actor_id, action=action, target_id=target_id))

    def log_audit(self, actor_id: Optional[int], action: str, target_id: Optional[str] = None) -> None:
        """Appends an audit entry and commits it."""
        self._add_audit(actor_id, action, target_id)
        self.db.commit()

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------
    def save_feature_record(
        self,
        image_name: str,
        emotion_label: str,
        fused_vector: np.ndarray,
        source_type: SourceType = SourceType.PHOTO,
        owner_id: Optional[int] = None,
        image_path: Optional[str] = None,
        confidence: float = 1.0,
        valence: float = 0.0,
        arousal: float = 0.0,
        is_public: bool = False,
        metadata_json: Optional[Dict[str, Any]] = None,
    ) -> FacialFeatureRecord:
        """Saves a fused feature record. Only photos can be public; stored photos need consent."""
        if fused_vector.ndim != 1:
            raise ValueError(f"Expected 1D vector; received shape={fused_vector.shape}.")
        if is_public and source_type != SourceType.PHOTO:
            raise ValueError("Only photos can be made public.")
        if source_type == SourceType.PHOTO and owner_id is not None:
            if not metadata_json or not metadata_json.get(CONSENT_KEY):
                raise ValueError("A stored photo must carry a consent timestamp.")

        record = FacialFeatureRecord(
            owner_id=owner_id,
            image_name=image_name,
            image_path=image_path,
            source_type=source_type,
            emotion_label=emotion_label,
            confidence=confidence,
            valence=valence,
            arousal=arousal,
            is_public=is_public,
            fused_vector=fused_vector.tolist(),
            metadata_json=metadata_json,
        )
        self.db.add(record)
        self.db.commit()
        self.db.refresh(record)
        return record

    # ------------------------------------------------------------------
    # Similarity search (privacy-aware)
    # ------------------------------------------------------------------
    def search_similar_faces(
        self,
        fused_vector: np.ndarray,
        top_k: int = 5,
        viewer_id: Optional[int] = None,
        filter_emotion: Optional[str] = None,
        source_type: SourceType = SourceType.PHOTO,
    ) -> List[Dict[str, Any]]:
        """
        Top-k cosine distance search (smaller distance = more similar).

        Visible records: public photos of any user, plus the viewer's own records.
        Private records of other users are never returned. The file name of another user's
        photo is replaced with a neutral label; `is_mine` marks the viewer's own records.
        """
        if fused_vector.ndim != 1:
            raise ValueError(f"Expected 1D query vector; received shape={fused_vector.shape}.")

        distance = FacialFeatureRecord.fused_vector.cosine_distance(fused_vector.tolist())

        visibility = FacialFeatureRecord.is_public.is_(True)
        if viewer_id is not None:
            visibility = or_(visibility, FacialFeatureRecord.owner_id == viewer_id)

        stmt = select(FacialFeatureRecord, distance.label("distance")).where(
            FacialFeatureRecord.deleted_at.is_(None),
            FacialFeatureRecord.image_path.is_not(None),  # only records with a viewable file
            FacialFeatureRecord.source_type == source_type,
            visibility,
        )
        if filter_emotion:
            stmt = stmt.where(FacialFeatureRecord.emotion_label == filter_emotion)

        stmt = stmt.order_by(distance).limit(top_k)
        rows = self.db.execute(stmt).all()

        results = []
        for record, dist in rows:
            is_mine = viewer_id is not None and record.owner_id == viewer_id
            results.append(
                {
                    "id": record.id,
                    # Own photos keep their name; other users' names are never shown
                    "image_name": record.image_name if is_mine else f"Public photo #{record.id}",
                    "emotion_label": record.emotion_label,
                    "confidence": float(record.confidence),
                    "distance": float(dist),
                    "is_mine": is_mine,
                }
            )
        return results

    # ------------------------------------------------------------------
    # Photo management
    # ------------------------------------------------------------------
    def list_user_photos(self, owner_id: int, limit: int = 50, offset: int = 0) -> List[FacialFeatureRecord]:
        """Returns the user's photos, newest first."""
        stmt = (
            select(FacialFeatureRecord)
            .where(
                FacialFeatureRecord.owner_id == owner_id,
                FacialFeatureRecord.source_type == SourceType.PHOTO,
                FacialFeatureRecord.deleted_at.is_(None),
            )
            .order_by(FacialFeatureRecord.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        return list(self.db.execute(stmt).scalars().all())

    def get_photo_for_viewer(self, record_id: int, viewer_id: int) -> Optional[FacialFeatureRecord]:
        """
        Returns a photo the viewer may see: their own, or a public one.
        Returns None if the photo does not exist or is private to someone else.
        The caller should log views of other users' photos with log_audit.
        """
        record = self.db.get(FacialFeatureRecord, record_id)
        if record is None or record.deleted_at is not None or record.source_type != SourceType.PHOTO:
            return None
        if record.owner_id == viewer_id or record.is_public:
            return record
        return None

    def set_photo_visibility(self, record_id: int, owner_id: int, is_public: bool) -> FacialFeatureRecord:
        """Changes a photo's visibility. Only the owner can do it. A photo without a file cannot be public."""
        record = self._owned_photo(record_id, owner_id)
        if is_public and not record.image_path:
            raise ValueError("This record has no image and cannot be made public.")
        record.is_public = is_public
        self._add_audit(owner_id, "photo.visibility", f"{record_id}:{'public' if is_public else 'private'}")
        self.db.commit()
        self.db.refresh(record)
        return record

    def delete_photo(self, record_id: int, owner_id: int) -> Optional[str]:
        """
        Deletes the photo row, including its feature vector and metadata.
        Returns the file path that the caller must remove from disk after this call returns.
        Raises PermissionError if the photo is not found or not owned by the user.
        """
        record = self._owned_photo(record_id, owner_id)
        path = record.image_path
        self.db.delete(record)
        self._add_audit(owner_id, "photo.delete", str(record_id))
        self.db.commit()
        return path

    def delete_all_user_photos(self, owner_id: int) -> List[str]:
        """
        Deletes all photo rows of a user (for account deletion).
        Returns the file paths the caller must remove from disk after the commit.
        """
        records = list(
            self.db.execute(
                select(FacialFeatureRecord).where(
                    FacialFeatureRecord.owner_id == owner_id,
                    FacialFeatureRecord.source_type == SourceType.PHOTO,
                )
            )
            .scalars()
            .all()
        )
        paths = [r.image_path for r in records if r.image_path]
        for record in records:
            self.db.delete(record)
        self._add_audit(owner_id, "user.photos_deleted", str(len(records)))
        self.db.commit()
        return paths

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _owned_photo(self, record_id: int, owner_id: int) -> FacialFeatureRecord:
        record = self.db.get(FacialFeatureRecord, record_id)
        if (
            record is None
            or record.deleted_at is not None
            or record.source_type != SourceType.PHOTO
            or record.owner_id != owner_id
        ):
            raise PermissionError("Photo not found or not owned by the user.")
        return record