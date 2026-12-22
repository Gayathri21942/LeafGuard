# LeafGuard production image — FastAPI backend + built React frontend.
# ONNX Runtime inference (no PyTorch) keeps RAM ~10x lower for free-tier
# cloud hosts (Render free = 512MB).

# ---------- Stage 1: build frontend ----------
FROM node:20-alpine AS frontend
WORKDIR /fe
COPY frontend/package*.json ./
RUN npm ci || npm install
COPY frontend/ ./
RUN npm run build

# ---------- Stage 2: Python backend ----------
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=300 \
    PIP_RETRIES=10

WORKDIR /app

COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

# App code, model package, metadata, migrations, weights
COPY model/ ./model/
COPY app/ ./app/
COPY data/class_names.txt data/disease_info.json ./data/
COPY alembic/ ./alembic/
COPY alembic.ini ./
COPY checkpoints/ ./checkpoints/

# Built frontend (served by FastAPI at /)
COPY --from=frontend /fe/dist ./frontend/dist

EXPOSE 7860

ENV PORT=7860 \
    INFERENCE_BACKEND=onnx

# init_db() in the app lifespan creates the schema via create_all, which
# works on both SQLite (dev) and Postgres (prod) — no Alembic step needed
# at container start (avoids silent crash-loops on migration issues).
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
