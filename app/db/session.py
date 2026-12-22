"""Database engine and session management.

Defaults to a local SQLite file for development. Set DATABASE_URL to a
PostgreSQL URL (e.g. postgresql+psycopg://user:pass@host/db) for production.
"""

import os
from collections.abc import Generator
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import Base

BASE_DIR = Path(__file__).resolve().parent.parent.parent

DATABASE_URL = os.getenv(
    "DATABASE_URL", f"sqlite:///{BASE_DIR / 'leafguard.db'}"
)

# Render/Postgres providers hand us a bare "postgresql://" URL, which SQLAlchemy
# 2.x resolves to the psycopg (v3) driver. We ship psycopg2-binary, so pin the
# dialect explicitly.
if DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = "postgresql+psycopg2://" + DATABASE_URL[len("postgresql://"):]

_connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=_connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db() -> None:
    """Create all tables (dev convenience; Alembic manages schema in prod)."""
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
