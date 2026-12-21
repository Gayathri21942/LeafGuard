"""Shared pytest fixtures.

Runs before any test module imports the app, so env vars here control where
the test database and uploads directory live (isolated temp files).
"""

import os
import tempfile

# Must be set before app.* modules are imported (engine/settings bind at import).
os.environ.setdefault(
    "DATABASE_URL", f"sqlite:///{tempfile.mktemp(suffix='.db', prefix='leafguard_test_')}"
)
os.environ.setdefault(
    "UPLOAD_DIR", tempfile.mkdtemp(prefix="leafguard_uploads_")
)
os.environ.setdefault(
    "JWT_SECRET", "test-secret-key-0123456789abcdef0123456789"
)
