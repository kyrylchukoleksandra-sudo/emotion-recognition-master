from dataclasses import dataclass
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent


def _parse_cors_origins(raw: str) -> list[str]:
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or ["http://localhost:5173", "http://localhost:3000"]


@dataclass(frozen=True)
class ImagePreprocessingConfig:
    """Immutable configuration for image preprocessing."""

    target_height: int = 224
    target_width: int = 224

    # Model input contract: RGB, float32, pixel range [0, 255].
    output_color_space: str = "RGB"
    output_dtype: str = "float32"
    output_min_value: float = 0.0
    output_max_value: float = 255.0

    # Preserve aspect ratio and pad instead of stretching the face crop.
    resize_mode: str = "letterbox"
    padding_rgb: tuple[int, int, int] = (127, 127, 127)

    # Apply CLAHE to luminance rather than independently to RGB channels.
    apply_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: tuple[int, int] = (8, 8)

    min_input_side: int = 32
    max_input_side: int = 8192


IMAGE_PREPROCESSING = ImagePreprocessingConfig()


class Settings:
    PROJECT_NAME: str = "Emotion Recognition API"
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    MODEL_ONNX_PATH: Path = BASE_DIR / "artifacts" / "models" / "classifier_v4_s41.onnx"
    FACE_LANDMARKER_PATH: Path = BASE_DIR / "artifacts" / "models" / "face_landmarker.task"
    UPLOAD_DIR: Path = Path(os.getenv("UPLOAD_DIR", str(BASE_DIR / "storage" / "uploads")))
    # Ансамбль для режиму "accurate": три моделі v4 з різними seed.
    # Primary (MODEL_ONNX_PATH) має бути одним із них або першим у списку, але не обов'язково.
    ENSEMBLE_ONNX_PATHS: list[str] = [
        "artifacts/models/classifier_v4_s41.onnx",
        "artifacts/models/classifier_v4_s42.onnx",
        "artifacts/models/classifier_v4_s43.onnx",
    ]
    SQLALCHEMY_DATABASE_URI: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://alexandrakirilchuk@localhost:5432/emotion_db",
    )

    SECRET_KEY: str = os.getenv("SECRET_KEY", "your-super-secret-key-change-in-production")
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 24 * 7

    CORS_ORIGINS: list[str] = _parse_cors_origins(
        os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000")
    )


settings = Settings()