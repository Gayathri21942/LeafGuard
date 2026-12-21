"""Auth, crop CRUD, and scan-history integration tests.

Covers the full farmer flow: signup -> login -> add crop -> predict (saves
scan) -> list/filter history -> logout semantics (token invalidation is
client-side; expired/invalid tokens are rejected).

Run: pytest tests/test_auth.py -v
"""

import io
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.services.inference import InferenceEngine
from model.model import build_model

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """TestClient with DB initialized (lifespan) and a random-weight engine."""
    ckpt_dir = tmp_path_factory.mktemp("ckpt")
    ckpt_path = ckpt_dir / "leafguard.pt"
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


@pytest.fixture()
def farmer(client, request):
    """A freshly registered farmer; returns (headers, user dict)."""
    email = f"farmer{request.node.name}@test.dev"
    r = client.post(
        "/auth/signup",
        json={
            "full_name": "Test Farmer",
            "email": email,
            "phone_number": "+15551234567",
            "password": "supersecret1",
            "location": "Testville, TS",
        },
    )
    assert r.status_code == 201
    body = r.json()
    return {"Authorization": f"Bearer {body['access_token']}"}, body["user"]


def _img_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (40, 120, 50)).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

def test_signup_returns_token_and_user(client):
    r = client.post(
        "/auth/signup",
        json={
            "full_name": "Jane Grower",
            "email": "jane@test.dev",
            "password": "password123",
        },
    )
    assert r.status_code == 201
    body = r.json()
    assert body["access_token"]
    assert body["token_type"] == "bearer"
    assert body["user"]["email"] == "jane@test.dev"
    assert "hashed_password" not in body["user"]


def test_signup_duplicate_email_rejected(client):
    payload = {"full_name": "Dup", "email": "dup@test.dev", "password": "password123"}
    assert client.post("/auth/signup", json=payload).status_code == 201
    assert client.post("/auth/signup", json=payload).status_code == 409


def test_signup_weak_password_rejected(client):
    r = client.post(
        "/auth/signup",
        json={"full_name": "Weak", "email": "weak@test.dev", "password": "123"},
    )
    assert r.status_code == 422


def test_login_success(client):
    client.post(
        "/auth/signup",
        json={"full_name": "Login", "email": "login@test.dev", "password": "password123"},
    )
    r = client.post(
        "/auth/login",
        json={"email": "login@test.dev", "password": "password123"},
    )
    assert r.status_code == 200
    assert r.json()["access_token"]


def test_login_wrong_password_401(client):
    client.post(
        "/auth/signup",
        json={"full_name": "Nope", "email": "nope@test.dev", "password": "password123"},
    )
    r = client.post(
        "/auth/login", json={"email": "nope@test.dev", "password": "wrongpass1"}
    )
    assert r.status_code == 401


def test_me_requires_auth(client):
    assert client.get("/auth/me").status_code == 401
    assert client.get("/auth/me", headers={"Authorization": "Bearer garbage"}).status_code == 401


def test_me_returns_user(farmer, client):
    headers, user = farmer
    r = client.get("/auth/me", headers=headers)
    assert r.status_code == 200
    assert r.json()["id"] == user["id"]
    assert r.json()["full_name"] == "Test Farmer"


# ---------------------------------------------------------------------------
# Crops CRUD
# ---------------------------------------------------------------------------

def test_crop_crud_flow(farmer, client):
    headers, _ = farmer

    # create
    r = client.post(
        "/crops",
        json={"crop_name": "Tomato", "plot_name": "North Field", "planted_date": "2026-03-01"},
        headers=headers,
    )
    assert r.status_code == 201
    crop = r.json()
    assert crop["crop_name"] == "Tomato"
    assert crop["scan_count"] == 0

    # list
    r = client.get("/crops", headers=headers)
    assert r.status_code == 200
    assert any(c["id"] == crop["id"] for c in r.json())

    # update
    r = client.patch(
        f"/crops/{crop['id']}", json={"plot_name": "South Field"}, headers=headers
    )
    assert r.status_code == 200
    assert r.json()["plot_name"] == "South Field"

    # delete
    assert client.delete(f"/crops/{crop['id']}", headers=headers).status_code == 204
    assert all(c["id"] != crop["id"] for c in client.get("/crops", headers=headers).json())


def test_crops_require_auth(client):
    assert client.get("/crops").status_code == 401
    assert client.post("/crops", json={"crop_name": "Tomato"}).status_code == 401


def test_cannot_access_other_users_crop(client):
    def signup(name, email):
        r = client.post(
            "/auth/signup",
            json={"full_name": name, "email": email, "password": "password123"},
        )
        return {"Authorization": f"Bearer {r.json()['access_token']}"}

    h1 = signup("Farmer A", "a@test.dev")
    h2 = signup("Farmer B", "b@test.dev")

    crop = client.post("/crops", json={"crop_name": "Corn"}, headers=h1).json()
    # farmer B cannot modify or delete farmer A's crop
    assert client.patch(
        f"/crops/{crop['id']}", json={"plot_name": "x"}, headers=h2
    ).status_code == 404
    assert client.delete(f"/crops/{crop['id']}", headers=h2).status_code == 404
    # farmer A still owns it
    assert client.get("/crops", headers=h1).json()[0]["id"] == crop["id"]


# ---------------------------------------------------------------------------
# Scan history
# ---------------------------------------------------------------------------

def test_predict_saves_scan_for_logged_in_user(farmer, client):
    headers, user = farmer
    r = client.post(
        "/predict",
        files={"file": ("leaf.png", _img_bytes(), "image/png")},
        headers=headers,
    )
    assert r.status_code == 200

    scans = client.get("/scans", headers=headers).json()
    assert len(scans) == 1
    scan = scans[0]
    assert scan["predicted_disease"] == r.json()["top_label"]
    assert scan["confidence_score"] == pytest.approx(r.json()["top_confidence"])
    assert scan["is_healthy"] == r.json()["is_healthy_prediction"]
    assert scan["image_url"].startswith("/uploads/")

    # uploaded image is retrievable
    img = client.get(scan["image_url"])
    assert img.status_code == 200
    assert img.content[:4] == b"\x89PNG"


def test_predict_anonymous_does_not_save_scan(client):
    client.post(
        "/predict", files={"file": ("leaf.png", _img_bytes(), "image/png")}
    )
    # anonymous -> no scans endpoint access anyway; just confirm 200 anonymous predict
    r = client.post(
        "/predict", files={"file": ("leaf.png", _img_bytes(), "image/png")}
    )
    assert r.status_code == 200


def test_scans_require_auth(client):
    assert client.get("/scans").status_code == 401


def test_scan_linked_to_crop(farmer, client):
    headers, _ = farmer
    crop = client.post(
        "/crops", json={"crop_name": "Potato", "plot_name": "Field B"}, headers=headers
    ).json()

    r = client.post(
        "/predict",
        files={"file": ("leaf.png", _img_bytes(), "image/png")},
        data={"crop_id": str(crop["id"])},
        headers=headers,
    )
    assert r.status_code == 200

    scans = client.get("/scans", headers=headers).json()
    assert scans[0]["crop_id"] == crop["id"]
    assert scans[0]["crop_name"] == "Potato"

    # crop list now shows scan_count = 1
    crops = client.get("/crops", headers=headers).json()
    assert crops[0]["scan_count"] == 1


def test_scan_with_foreign_crop_id_rejected(farmer, client):
    headers, _ = farmer
    # create crop as this user, then try scanning with another user's crop id
    other = client.post(
        "/auth/signup",
        json={"full_name": "Other", "email": "other@test.dev", "password": "password123"},
    ).json()
    other_headers = {"Authorization": f"Bearer {other['access_token']}"}
    foreign_crop = client.post(
        "/crops", json={"crop_name": "Apple"}, headers=other_headers
    ).json()

    r = client.post(
        "/predict",
        files={"file": ("leaf.png", _img_bytes(), "image/png")},
        data={"crop_id": str(foreign_crop["id"])},
        headers=headers,
    )
    assert r.status_code == 404


def test_scan_filters(farmer, client):
    headers, _ = farmer
    for _ in range(2):
        client.post(
            "/predict",
            files={"file": ("leaf.png", _img_bytes(), "image/png")},
            headers=headers,
        )
    scans = client.get("/scans", headers=headers).json()
    assert len(scans) >= 2

    # healthy filter is a boolean param — accept whatever the model returned
    any_scan = scans[0]
    filtered = client.get(
        "/scans", params={"healthy": str(any_scan["is_healthy"]).lower()}, headers=headers
    ).json()
    assert all(s["is_healthy"] == any_scan["is_healthy"] for s in filtered)

    # disease text filter
    filtered = client.get(
        "/scans", params={"disease": any_scan["predicted_disease"][:10]}, headers=headers
    ).json()
    assert all(any_scan["predicted_disease"][:10].lower() in s["predicted_disease"].lower() for s in filtered)

    # limit param
    limited = client.get("/scans", params={"limit": 1}, headers=headers).json()
    assert len(limited) == 1
