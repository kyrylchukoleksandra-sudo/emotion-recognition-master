"""FastAPI application entry point."""

import logging

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.auth import router as auth_router
from backend.app.api.routes import features_router, health_router, predictions_router
from backend.app.api.routes.photos import router as photos_router
from backend.app.core.config import settings
from backend.app.db import models  # noqa: F401 - registers SQLAlchemy models on metadata
from backend.app.db.session import Base, engine
from backend.app.ml.landmarks.errors import LandmarkExtractionError, NoFaceDetectedError

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

app = FastAPI(
    title=getattr(settings, "PROJECT_NAME", "Facial Emotion Recognition API"),
    version="1.0.0",
    description="REST API for facial emotion recognition and pgvector similarity search",
    openapi_url="/api/v1/openapi.json",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

Base.metadata.create_all(bind=engine)


@app.exception_handler(NoFaceDetectedError)
@app.exception_handler(LandmarkExtractionError)
async def face_detection_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": f"Face detection failed: {str(exc)}", "code": "NO_FACE_DETECTED"},
    )


app.include_router(health_router, prefix="/api/v1", tags=["Health"])
app.include_router(predictions_router, prefix="/api/v1", tags=["Predictions & Uploads"])
app.include_router(features_router, prefix="/api/v1", tags=["Features & Search"])
app.include_router(auth_router, prefix="/api/v1", tags=["Authentication"])
app.include_router(photos_router, prefix="/api/v1", tags=["Photos"])


@app.get("/", tags=["Root"])
def root():
    """Root endpoint providing links to documentation and health status."""
    return {
        "message": "Emotion Recognition API is running.",
        "docs": "/docs",
        "health": "/api/v1/health",
    }