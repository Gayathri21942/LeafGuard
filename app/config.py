"""Application settings loaded from environment variables."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings:
    # Model
    CHECKPOINT_PATH: str = os.getenv(
        "CHECKPOINT_PATH", str(BASE_DIR / "checkpoints" / "leafguard.pt")
    )
    ONNX_PATH: str = os.getenv(
        "ONNX_PATH", str(BASE_DIR / "checkpoints" / "leafguard.onnx")
    )
    INFERENCE_BACKEND: str = os.getenv("INFERENCE_BACKEND", "auto")  # auto|onnx|torch
    DEVICE: str = os.getenv("DEVICE", "auto")  # auto | cpu | cuda
    TOP_K: int = int(os.getenv("TOP_K", "3"))

    # Confidence thresholds
    MIN_CONFIDENCE: float = float(os.getenv("MIN_CONFIDENCE", "0.60"))
    HEALTHY_MARGIN: float = float(os.getenv("HEALTHY_MARGIN", "0.15"))

    # Data
    CLASS_NAMES_PATH: str = os.getenv(
        "CLASS_NAMES_PATH", str(BASE_DIR / "data" / "class_names.txt")
    )
    DISEASE_INFO_PATH: str = os.getenv(
        "DISEASE_INFO_PATH", str(BASE_DIR / "data" / "disease_info.json")
    )

    # CORS (comma-separated origins, or "*" for development)
    CORS_ORIGINS: list[str] = [
        o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()
    ]

    # Image storage: "local" (uploads/ dir) or "cloudinary"
    IMAGE_STORAGE: str = os.getenv("IMAGE_STORAGE", "local")
    UPLOAD_DIR: str = os.getenv("UPLOAD_DIR", str(BASE_DIR / "uploads"))

    # Frontend build to serve in production (optional)
    FRONTEND_DIST: str = os.getenv(
        "FRONTEND_DIST", str(BASE_DIR / "frontend" / "dist")
    )


settings = Settings()
