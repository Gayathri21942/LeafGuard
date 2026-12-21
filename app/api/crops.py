"""Farmer crop inventory and scan history endpoints."""

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api import schemas
from app.api.deps import get_current_user
from app.db.models import FarmerCrop, ScanHistory, User
from app.db.session import get_db

router = APIRouter(tags=["crops", "history"])


# ---------------------------------------------------------------------------
# Crops CRUD
# ---------------------------------------------------------------------------

@router.get("/crops", response_model=list[schemas.CropOut])
def list_crops(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = db.execute(
        select(FarmerCrop, func.count(ScanHistory.id).label("scan_count"))
        .outerjoin(ScanHistory, ScanHistory.crop_id == FarmerCrop.id)
        .where(FarmerCrop.user_id == user.id)
        .group_by(FarmerCrop.id)
        .order_by(FarmerCrop.created_at.desc())
    ).all()
    return [
        schemas.CropOut(
            id=c.id,
            crop_name=c.crop_name,
            plot_name=c.plot_name,
            planted_date=c.planted_date,
            created_at=c.created_at,
            scan_count=count,
        )
        for c, count in rows
    ]


@router.post("/crops", response_model=schemas.CropOut, status_code=201)
def create_crop(
    payload: schemas.CropCreate,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    crop = FarmerCrop(
        user_id=user.id,
        crop_name=payload.crop_name.strip(),
        plot_name=payload.plot_name,
        planted_date=payload.planted_date,
    )
    db.add(crop)
    db.commit()
    db.refresh(crop)
    out = schemas.CropOut.model_validate(crop)
    out.scan_count = 0
    return out


@router.patch("/crops/{crop_id}", response_model=schemas.CropOut)
def update_crop(
    crop_id: int,
    payload: schemas.CropUpdate,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    crop = db.get(FarmerCrop, crop_id)
    if crop is None or crop.user_id != user.id:
        raise HTTPException(status_code=404, detail="Crop not found")

    for field, value in payload.model_dump(exclude_unset=True).items():
        setattr(crop, field, value.strip() if isinstance(value, str) else value)
    db.commit()
    db.refresh(crop)
    count = db.scalar(
        select(func.count(ScanHistory.id)).where(ScanHistory.crop_id == crop.id)
    ) or 0
    out = schemas.CropOut.model_validate(crop)
    out.scan_count = count
    return out


@router.delete("/crops/{crop_id}", status_code=204)
def delete_crop(
    crop_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    crop = db.get(FarmerCrop, crop_id)
    if crop is None or crop.user_id != user.id:
        raise HTTPException(status_code=404, detail="Crop not found")
    db.delete(crop)  # scans keep their rows; crop_id -> NULL via SET NULL
    db.commit()


# ---------------------------------------------------------------------------
# Scan history
# ---------------------------------------------------------------------------

@router.get("/scans", response_model=list[schemas.ScanOut])
def list_scans(
    crop_id: int | None = Query(default=None),
    healthy: bool | None = Query(default=None),
    disease: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    stmt = (
        select(ScanHistory, FarmerCrop.crop_name)
        .outerjoin(FarmerCrop, ScanHistory.crop_id == FarmerCrop.id)
        .where(ScanHistory.user_id == user.id)
        .order_by(ScanHistory.scanned_at.desc())
        .limit(limit)
        .offset(offset)
    )
    if crop_id is not None:
        stmt = stmt.where(ScanHistory.crop_id == crop_id)
    if healthy is not None:
        stmt = stmt.where(ScanHistory.is_healthy == healthy)
    if disease:
        stmt = stmt.where(ScanHistory.predicted_disease.ilike(f"%{disease}%"))

    rows = db.execute(stmt).all()
    return [
        schemas.ScanOut(
            id=s.id,
            crop_id=s.crop_id,
            crop_name=crop_name,
            image_url=s.image_url,
            predicted_disease=s.predicted_disease,
            confidence_score=s.confidence_score,
            is_healthy=s.is_healthy,
            treatment=s.treatment,
            scanned_at=s.scanned_at,
        )
        for s, crop_name in rows
    ]


@router.get("/scans/{scan_id}", response_model=schemas.ScanOut)
def get_scan(
    scan_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    scan = db.get(ScanHistory, scan_id)
    if scan is None or scan.user_id != user.id:
        raise HTTPException(status_code=404, detail="Scan not found")
    crop_name = (
        db.scalar(
            select(FarmerCrop.crop_name).where(FarmerCrop.id == scan.crop_id)
        )
        if scan.crop_id
        else None
    )
    return schemas.ScanOut(
        id=scan.id,
        crop_id=scan.crop_id,
        crop_name=crop_name,
        image_url=scan.image_url,
        predicted_disease=scan.predicted_disease,
        confidence_score=scan.confidence_score,
        is_healthy=scan.is_healthy,
        treatment=scan.treatment,
        scanned_at=scan.scanned_at,
    )
