"""SQLAlchemy models for users, emotion vectors, reports, and audit logging (pgvector)."""

from __future__ import annotations

import datetime
import enum
from typing import Any, Dict, Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.session import Base

# Fused vector dimension (visual embedding + geometric/blendshape features from Module 3.9)
FUSED_VECTOR_DIMENSION = 1021


def _enum_values(enum_cls):
    """Store lowercase values (e.g. 'photo') instead of member names (e.g. 'PHOTO') in the DB."""
    return [member.value for member in enum_cls]


class UserRole(str, enum.Enum):
    """Roles. Stored by member name (USER, TECHNICIAN, ADMIN) as in the existing DB enum."""

    USER = "user"
    TECHNICIAN = "technician"
    ADMIN = "admin"


class SourceType(str, enum.Enum):
    """Where the analyzed data came from."""

    PHOTO = "photo"
    VIDEO = "video"
    WEBCAM = "webcam"


class ReportType(str, enum.Enum):
    """Report audience: user-facing, technical (QA/ML), or model evaluation."""

    USER = "user"
    TECHNICAL = "technical"
    EVALUATION = "evaluation"


# One shared Enum object for every column that uses the same PostgreSQL type
source_type_enum = Enum(
    SourceType,
    name="source_type_enum",
    values_callable=_enum_values,
)
report_type_enum = Enum(
    ReportType,
    name="report_type_enum",
    values_callable=_enum_values,
)


class User(Base):
    """User account model supporting Google OAuth and role-based access control."""

    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True, autoincrement=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    full_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    picture_url: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    google_id: Mapped[Optional[str]] = mapped_column(String(255), unique=True, nullable=True)
    role: Mapped[UserRole] = mapped_column(
        Enum(UserRole, name="user_role_enum"),
        default=UserRole.USER,
        nullable=False,
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Deleting a user deletes all their records and reports (ON DELETE CASCADE)
    records: Mapped[list[FacialFeatureRecord]] = relationship(
        "FacialFeatureRecord", back_populates="owner", cascade="all, delete-orphan"
    )
    reports: Mapped[list[Report]] = relationship(
        "Report", back_populates="user", cascade="all, delete-orphan"
    )


class FacialFeatureRecord(Base):
    """Stores fused emotion feature vectors, metrics, privacy flag, and image metadata."""

    __tablename__ = "facial_features"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True, autoincrement=True)

    # Owner of the record (NULL only for legacy rows without an owner)
    owner_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )

    image_name: Mapped[str] = mapped_column(String(255), nullable=False)
    # Path to the image file on disk (images are NOT stored in the database)
    image_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    source_type: Mapped[SourceType] = mapped_column(
        source_type_enum,
        default=SourceType.PHOTO,
        nullable=False,
    )

    emotion_label: Mapped[str] = mapped_column(String(50), nullable=False, index=True)
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)

    # Cognitive dimension metrics (heuristic, see predictor.py)
    valence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    arousal: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    # Public (visible for similarity search) vs private (visible only to the owner)
    is_public: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, index=True)

    # 1021-dimensional L2-normalized fused feature vector
    fused_vector: Mapped[list[float]] = mapped_column(
        Vector(FUSED_VECTOR_DIMENSION), nullable=False
    )

    metadata_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONB, nullable=True)

    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Soft delete: NULL = active. Queries must filter deleted_at IS NULL.
    deleted_at: Mapped[Optional[datetime.datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True, index=True
    )

    owner: Mapped[Optional[User]] = relationship("User", back_populates="records")

    __table_args__ = (
        Index(
            "idx_facial_features_fused_vector_cosine",
            fused_vector,
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"fused_vector": "vector_cosine_ops"},
        ),
    )


class Report(Base):
    """Saved analysis report. Owned by a user and deleted together with the user."""

    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    type: Mapped[ReportType] = mapped_column(
        report_type_enum,
        default=ReportType.USER,
        nullable=False,
    )
    source_type: Mapped[SourceType] = mapped_column(
        source_type_enum,
        nullable=False,
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Analysis settings used for this report (TTA, mode, sampling FPS, threshold, ...)
    settings_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSONB, nullable=True)
    # SHA-256 of the ONNX model file used, to reproduce the result
    model_sha256: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    summary_json: Mapped[Dict[str, Any]] = mapped_column(JSONB, nullable=False)
    timeline_json: Mapped[Optional[Any]] = mapped_column(JSONB, nullable=True)
    is_private: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    user: Mapped[User] = relationship("User", back_populates="reports")


class AuditLog(Base):
    """Journal of security-relevant actions (role changes, moderation, access to private data)."""

    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True, autoincrement=True)
    actor_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    action: Mapped[str] = mapped_column(String(64), nullable=False)
    target_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )