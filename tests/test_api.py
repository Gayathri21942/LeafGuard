"""API & backend integration tests for LeafGuard.

Covers POST /predict happy paths, schema validation, error handling,
and the low-confidence / non-leaf warning path (via a stubbed engine).

Run: pytest tests/test_api.py -v
"""

import io
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.services.inference import InferenceEngine, InvalidImageError
from model.model import build_model

ROOT = Path(__file__).resolve().parent.parent
TEST_IMAGES = Path(__file__).resolve().parent / "test_images"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """TestClient backed by a real checkpoint if present, else random weights."""
    ckpt_dir = tmp_path_factory.mktemp("ckpt")
    ckpt_path = ckpt_dir / "leafguard.pt"
    real_ckpt = ROOT / "checkpoints" / "leafguard.pt"

    if real_ckpt.exists():
        ckpt_path = real_ckpt  # use the trained weights directly
    else:
        class_names = [
            line.strip()
            for line in (ROOT / "data" / "class_names.txt").read_text().splitlines()
            if line.strip()
        ]
        model = build_model(num_classes=len(class_names), pretrained=False)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "num_classes": len(class_names),
            },
            ckpt_path,
        )

    engine = InferenceEngine(checkpoint_path=ckpt_path, top_k=3)
    engine.load()

    with TestClient(app) as c:
        c.app.state.engine = engine
        yield c


class StubEngine:
    """Minimal engine stub returning a canned low-confidence prediction."""

    model_loaded = True
    device = "cpu"
    class_names = ["Tomato___healthy", "Background_without_leaves"]

    def predict(self, image_bytes: bytes) -> dict:
        return {
            "top_predictions": [
                {
                    "rank": 1,
                    "class_index": 0,
                    "label": "Tomato___healthy",
                    "confidence": 0.31,
                },
                {
                    "rank": 2,
                    "class_index": 1,
                    "label": "Background_without_leaves",
                    "confidence": 0.28,
                },
            ],
            "top_label": "Tomato___healthy",
            "top_confidence": 0.31,
            "healthy_confidence": 0.31,
            "is_healthy_prediction": True,
            "low_confidence": True,
            "warning": "Low confidence prediction — not a clear leaf image.",
        }


@pytest.fixture
def stub_client():
    with TestClient(app) as c:
        c.app.state.engine = StubEngine()
        yield c


def _make_image_bytes(fmt="PNG", size=(64, 64), color=(34, 139, 34)) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Health & metadata endpoints
# ---------------------------------------------------------------------------

def test_root(client):
    r = client.get("/")
    assert r.status_code == 200


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["num_classes"] == 39


def test_classes_endpoint(client):
    r = client.get("/classes")
    assert r.status_code == 200
    classes = r.json()
    assert len(classes) == 39
    assert classes[0]["label"] == "Apple___Apple_scab"
    assert all("display_name" in c for c in classes)


# ---------------------------------------------------------------------------
# POST /predict — happy paths
# ---------------------------------------------------------------------------

def test_predict_valid_jpg(client):
    r = client.post(
        "/predict",
        files={"file": ("leaf.jpg", _make_image_bytes("JPEG"), "image/jpeg")},
    )
    assert r.status_code == 200
    _assert_predict_schema(r.json())


def test_predict_valid_png(client):
    r = client.post(
        "/predict",
        files={"file": ("leaf.png", _make_image_bytes("PNG"), "image/png")},
    )
    assert r.status_code == 200
    _assert_predict_schema(r.json())


def test_predict_real_leaf_image(client):
    """Upload a real dataset leaf photo end-to-end."""
    img = (TEST_IMAGES / "Grape___healthy.jpg").read_bytes()
    r = client.post(
        "/predict", files={"file": ("grape.jpg", img, "image/jpeg")}
    )
    assert r.status_code == 200
    body = r.json()
    _assert_predict_schema(body)
    assert body["top_predictions"][0]["disease"]["display_name"]


def _assert_predict_schema(body: dict) -> None:
    """Assert the full response contract."""
    for key in (
        "filename",
        "top_predictions",
        "top_label",
        "top_confidence",
        "healthy_confidence",
        "is_healthy_prediction",
        "low_confidence",
    ):
        assert key in body, f"missing key: {key}"

    assert len(body["top_predictions"]) == 3
    for i, p in enumerate(body["top_predictions"], start=1):
        assert p["rank"] == i
        assert 0.0 <= p["confidence"] <= 1.0
        disease = p["disease"]
        for field in (
            "display_name",
            "crop",
            "is_healthy",
            "description",
            "prevention",
            "recommended_supplement",
        ):
            assert field in disease, f"missing disease field: {field}"
        assert isinstance(disease["prevention"], list)
        assert disease["prevention"], "prevention list must not be empty"


# ---------------------------------------------------------------------------
# POST /predict — error handling
# ---------------------------------------------------------------------------

def test_predict_rejects_non_image(client):
    r = client.post(
        "/predict",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert r.status_code in (400, 422)


def test_predict_rejects_pdf(client):
    r = client.post(
        "/predict",
        files={"file": ("doc.pdf", b"%PDF-1.4 fake", "application/pdf")},
    )
    assert r.status_code in (400, 422)


def test_predict_rejects_empty_file(client):
    r = client.post(
        "/predict",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert r.status_code in (400, 422)


def test_predict_rejects_corrupted_image(client):
    """Valid content-type but undecodable bytes -> graceful 4xx, never 500."""
    r = client.post(
        "/predict",
        files={"file": ("corrupt.jpg", b"\xff\xd8\xff corrupted garbage", "image/jpeg")},
    )
    assert r.status_code in (400, 422)
    assert r.status_code < 500


def test_predict_missing_file(client):
    r = client.post("/predict")
    assert r.status_code == 422


def test_predict_oversized_rejected_or_413(client):
    big = b"\x89PNG" + b"0" * (16 * 1024 * 1024)
    r = client.post(
        "/predict", files={"file": ("big.png", big, "image/png")}
    )
    assert r.status_code in (400, 413, 422)
    assert r.status_code < 500


# ---------------------------------------------------------------------------
# Low-confidence / non-leaf warning
# ---------------------------------------------------------------------------

def test_low_confidence_returns_warning(stub_client):
    img = _make_image_bytes("JPEG")
    r = stub_client.post(
        "/predict", files={"file": ("blurry.jpg", img, "image/jpeg")}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["low_confidence"] is True
    assert body["warning"] is not None
    assert "confidence" in body["warning"].lower() or "leaf" in body["warning"].lower()


def test_low_confidence_top_prediction_still_returned(stub_client):
    """Even uncertain predictions return structured top-3 data."""
    img = _make_image_bytes("PNG")
    r = stub_client.post(
        "/predict", files={"file": ("unclear.png", img, "image/png")}
    )
    assert r.status_code == 200
    body = r.json()
    assert len(body["top_predictions"]) >= 1
    assert body["top_predictions"][0]["confidence"] < 0.40
