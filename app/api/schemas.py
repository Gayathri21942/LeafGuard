"""Pydantic request/response schemas for the LeafGuard API."""

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class DiseaseInfo(BaseModel):
    display_name: str
    crop: str
    is_healthy: bool
    description: str
    prevention: list[str]
    recommended_supplement: str


class Prediction(BaseModel):
    rank: int
    class_index: int
    label: str
    confidence: float = Field(ge=0.0, le=1.0)
    disease: DiseaseInfo


class PredictResponse(BaseModel):
    filename: str
    top_predictions: list[Prediction]
    top_label: str
    top_confidence: float
    healthy_confidence: float
    is_healthy_prediction: bool
    low_confidence: bool
    warning: str | None = None


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    num_classes: int
    device: str


class ClassInfo(BaseModel):
    index: int
    label: str
    display_name: str


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

class SignupRequest(BaseModel):
    full_name: str = Field(min_length=2, max_length=120)
    email: EmailStr
    phone_number: str | None = Field(default=None, max_length=20)
    password: str = Field(min_length=8, max_length=128)
    location: str | None = Field(default=None, max_length=255)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    full_name: str
    email: str
    phone_number: str | None
    location: str | None
    created_at: datetime


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


# ---------------------------------------------------------------------------
# Crops
# ---------------------------------------------------------------------------

class CropCreate(BaseModel):
    crop_name: str = Field(min_length=1, max_length=100)
    plot_name: str | None = Field(default=None, max_length=120)
    planted_date: date | None = None


class CropUpdate(BaseModel):
    crop_name: str | None = Field(default=None, min_length=1, max_length=100)
    plot_name: str | None = Field(default=None, max_length=120)
    planted_date: date | None = None


class CropOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    crop_name: str
    plot_name: str | None
    planted_date: date | None
    created_at: datetime
    scan_count: int = 0


# ---------------------------------------------------------------------------
# Scan history
# ---------------------------------------------------------------------------

class ScanOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    crop_id: int | None
    crop_name: str | None = None
    image_url: str
    predicted_disease: str
    confidence_score: float
    is_healthy: bool
    treatment: str | None
    scanned_at: datetime
