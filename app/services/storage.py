"""Image storage backends for scan uploads.

Two implementations:
  - LocalStorage    — writes to UPLOAD_DIR, served at /uploads (dev/default)
  - CloudinaryStorage — uploads via Cloudinary, returns hosted URL (production)

Selected via IMAGE_STORAGE env var: "local" (default) or "cloudinary".
Cloudinary requires CLOUDINARY_URL (or CLOUDINARY_CLOUD_NAME + API_KEY + API_SECRET).
"""

import os
import uuid
from pathlib import Path

from app.config import settings

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _ext_for(filename: str) -> str:
    ext = Path(filename).suffix.lower()
    return ext if ext in ALLOWED_EXTS else ".jpg"


class LocalStorage:
    def __init__(self, upload_dir: str):
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    def save(self, image_bytes: bytes, user_id: int, filename: str) -> str:
        user_dir = self.upload_dir / str(user_id)
        user_dir.mkdir(parents=True, exist_ok=True)
        stored = user_dir / f"{uuid.uuid4().hex}{_ext_for(filename)}"
        stored.write_bytes(image_bytes)
        return f"/uploads/{user_id}/{stored.name}"


class CloudinaryStorage:
    def __init__(self) -> None:
        cloudinary_url = os.getenv("CLOUDINARY_URL")
        if not cloudinary_url:
            cloud_name = os.getenv("CLOUDINARY_CLOUD_NAME")
            api_key = os.getenv("CLOUDINARY_API_KEY")
            api_secret = os.getenv("CLOUDINARY_API_SECRET")
            if not (cloud_name and api_key and api_secret):
                raise RuntimeError(
                    "Cloudinary storage selected but credentials missing. "
                    "Set CLOUDINARY_URL or CLOUDINARY_CLOUD_NAME/API_KEY/API_SECRET."
                )
            import cloudinary

            cloudinary.config(
                cloud_name=cloud_name, api_key=api_key, api_secret=api_secret, secure=True
            )
        else:
            import cloudinary

            cloudinary.config(cloudinary_url)

    def save(self, image_bytes: bytes, user_id: int, filename: str) -> str:
        import cloudinary.uploader

        result = cloudinary.uploader.upload(
            image_bytes,
            folder=f"leafguard/{user_id}",
            public_id=uuid.uuid4().hex,
            resource_type="image",
            overwrite=False,
        )
        return result["secure_url"]


_storage = None


def get_storage():
    """Return the configured storage backend (singleton)."""
    global _storage
    if _storage is None:
        backend = os.getenv("IMAGE_STORAGE", "local").lower()
        if backend == "cloudinary":
            try:
                _storage = CloudinaryStorage()
            except Exception:
                # Missing/invalid Cloudinary credentials — fall back to local
                # disk rather than crashing every authenticated scan.
                _storage = LocalStorage(settings.UPLOAD_DIR)
        else:
            _storage = LocalStorage(settings.UPLOAD_DIR)
    return _storage
