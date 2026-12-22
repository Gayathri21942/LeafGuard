"""LeafGuard FastAPI application entrypoint.

Run locally:
    uvicorn app.main:app --reload --port 8000
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.auth import router as auth_router
from app.api.crops import router as crops_router
from app.api.routes import router
from app.config import settings
from app.db.session import init_db
from app.services.disease_info import DiseaseInfoService
from app.services.onnx_inference import OnnxInferenceEngine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("leafguard")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize DB, then load model checkpoint and disease metadata."""
    init_db()

    disease_service = DiseaseInfoService(
        settings.DISEASE_INFO_PATH, settings.CLASS_NAMES_PATH
    )
    app.state.disease_service = disease_service

    backend = settings.INFERENCE_BACKEND
    if backend == "auto":
        backend = "onnx" if Path(settings.ONNX_PATH).exists() else "torch"

    if backend == "onnx":
        engine = OnnxInferenceEngine(
            onnx_path=settings.ONNX_PATH,
            top_k=settings.TOP_K,
            min_confidence=settings.MIN_CONFIDENCE,
            healthy_margin=settings.HEALTHY_MARGIN,
        )
    else:
        from app.services.inference import InferenceEngine

        engine = InferenceEngine(
            checkpoint_path=settings.CHECKPOINT_PATH,
            device=settings.DEVICE,
            top_k=settings.TOP_K,
            min_confidence=settings.MIN_CONFIDENCE,
            healthy_margin=settings.HEALTHY_MARGIN,
        )
    app.state.engine = engine

    try:
        engine.load()
        logger.info(
            "Loaded checkpoint %s (%d classes) on %s",
            settings.CHECKPOINT_PATH,
            len(engine.class_names),
            engine.device,
        )
    except FileNotFoundError as exc:
        logger.warning("Model not loaded: %s", exc)
    except Exception:
        logger.exception("Failed to load model checkpoint")

    yield


app = FastAPI(
    title="LeafGuard API",
    description="Plant leaf disease detection and treatment recommendations.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
app.include_router(auth_router)
app.include_router(crops_router)

# Serve uploaded scan images
_upload_dir = Path(settings.UPLOAD_DIR)
_upload_dir.mkdir(parents=True, exist_ok=True)
app.mount("/uploads", StaticFiles(directory=_upload_dir), name="uploads")


@app.get("/")
def root():
    index = _frontend_dist / "index.html"
    if _frontend_dist.exists() and index.exists():
        return FileResponse(index)
    return {"name": "LeafGuard API", "docs": "/docs", "health": "/health"}


# Serve the built React frontend in production when present.
_frontend_dist = Path(settings.FRONTEND_DIST)
if _frontend_dist.exists():
    app.mount("/assets", StaticFiles(directory=_frontend_dist / "assets"), name="assets")

    @app.get("/{full_path:path}")
    def serve_frontend(full_path: str):
        index = _frontend_dist / "index.html"
        candidate = (_frontend_dist / full_path).resolve()
        if full_path and candidate.is_file() and str(candidate).startswith(
            str(_frontend_dist.resolve())
        ):
            return FileResponse(candidate)
        return FileResponse(index)
