"""API routes for LeafGuard."""

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from sqlalchemy.orm import Session

from app.api import schemas
from app.api.deps import get_current_user, get_optional_user
from app.config import settings
from app.db.models import FarmerCrop, ScanHistory, User
from app.db.session import get_db
from app.services.disease_info import DiseaseInfoService
from app.services.engine_errors import (
    InvalidImageError,
    ModelNotLoadedError,
)

# The engine is either app.services.inference.InferenceEngine (torch) or
# app.services.onnx_inference.OnnxInferenceEngine; both expose the same
# predict()/load()/model_loaded/class_names/device interface.
InferenceEngine = object

router = APIRouter()


def get_engine(request: Request) -> InferenceEngine:
    engine: InferenceEngine | None = getattr(request.app.state, "engine", None)
    if engine is None or not engine.model_loaded:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded. Place a trained checkpoint at "
            f"{settings.CHECKPOINT_PATH} and restart the server.",
        )
    return engine


def get_disease_service(request: Request) -> DiseaseInfoService:
    service: DiseaseInfoService | None = getattr(request.app.state, "disease_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Disease metadata not loaded.")
    return service


def _save_scan_image(user_id: int, image_bytes: bytes, filename: str) -> str:
    """Persist an uploaded scan image via the configured storage backend."""
    from app.services.storage import get_storage

    return get_storage().save(image_bytes, user_id, filename or "leaf.jpg")


@router.post("/predict", response_model=schemas.PredictResponse)
async def predict(
    file: UploadFile = File(...),
    crop_id: int | None = Form(default=None),
    engine: InferenceEngine = Depends(get_engine),
    disease_service: DiseaseInfoService = Depends(get_disease_service),
    user: User | None = Depends(get_optional_user),
    db: Session = Depends(get_db),
):
    """Accept a leaf image upload and return disease predictions with treatment info.

    When a valid Bearer token is supplied, the scan is saved to the farmer's
    history (and the image stored under uploads/). ``crop_id`` optionally links
    the scan to one of the farmer's registered crops.
    """
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(image_bytes) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image exceeds 15 MB limit.")

    try:
        result = engine.predict(image_bytes)
    except InvalidImageError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    top_predictions = []
    for pred in result["top_predictions"]:
        info = disease_service.get_info(pred["label"])
        top_predictions.append(
            schemas.Prediction(
                rank=pred["rank"],
                class_index=pred["class_index"],
                label=pred["label"],
                confidence=pred["confidence"],
                disease=schemas.DiseaseInfo(**info),
            )
        )

    # Persist scan + image for authenticated farmers
    if user is not None:
        if crop_id is not None:
            crop = db.get(FarmerCrop, crop_id)
            if crop is None or crop.user_id != user.id:
                raise HTTPException(status_code=404, detail="Crop not found")
        image_url = _save_scan_image(user.id, image_bytes, file.filename or "leaf.jpg")
        top_info = disease_service.get_info(result["top_label"])
        db.add(
            ScanHistory(
                user_id=user.id,
                crop_id=crop_id,
                image_url=image_url,
                predicted_disease=result["top_label"],
                confidence_score=result["top_confidence"],
                is_healthy=result["is_healthy_prediction"],
                treatment=top_info.get("recommended_supplement"),
            )
        )
        db.commit()

    return schemas.PredictResponse(
        filename=file.filename or "upload",
        top_predictions=top_predictions,
        top_label=result["top_label"],
        top_confidence=result["top_confidence"],
        healthy_confidence=result["healthy_confidence"],
        is_healthy_prediction=result["is_healthy_prediction"],
        low_confidence=result["low_confidence"],
        warning=result["warning"],
    )


@router.get("/health", response_model=schemas.HealthResponse)
def health(request: Request):
    engine: InferenceEngine | None = getattr(request.app.state, "engine", None)
    return schemas.HealthResponse(
        status="ok",
        model_loaded=bool(engine and engine.model_loaded),
        num_classes=len(engine.class_names) if engine else 0,
        device=str(engine.device) if engine else "unknown",
    )


@router.get("/classes", response_model=list[schemas.ClassInfo])
def classes(
    engine: InferenceEngine = Depends(get_engine),
    disease_service: DiseaseInfoService = Depends(get_disease_service),
):
    """List all class labels with display names."""
    return [
        schemas.ClassInfo(
            index=i,
            label=label,
            display_name=disease_service.get_info(label)["display_name"],
        )
        for i, label in enumerate(engine.class_names)
    ]
