"""ML model & inference unit tests for LeafGuard.

Covers tensor shapes, probability normalization, preprocessing, and
known-sample accuracy against tests/test_images/.

Run: pytest tests/test_inference.py -v
"""

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from app.services.inference import InferenceEngine
from model.model import NUM_CLASSES, build_model
from model.preprocess import (
    get_inference_transform,
    get_train_transforms,
    get_val_transforms,
)

ROOT = Path(__file__).resolve().parent.parent
TEST_IMAGES = Path(__file__).resolve().parent / "test_images"
CHECKPOINT = ROOT / "checkpoints" / "leafguard.pt"


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def model():
    """Randomly-initialized EfficientNet-B0 (no weight download)."""
    m = build_model(num_classes=NUM_CLASSES, pretrained=False)
    m.eval()
    return m


@pytest.fixture(scope="module")
def engine():
    """Real trained checkpoint — skipped entirely if weights are absent."""
    if not CHECKPOINT.exists():
        pytest.skip("Trained checkpoint not found at checkpoints/leafguard.pt")
    eng = InferenceEngine(checkpoint_path=CHECKPOINT, top_k=3)
    eng.load()
    return eng


# ---------------------------------------------------------------------------
# 1. Tensor shape & output validation
# ---------------------------------------------------------------------------

def test_model_output_shape(model):
    """Dummy (1, 3, 224, 224) tensor -> logits (1, 39)."""
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (1, NUM_CLASSES)
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


def test_model_eval_mode_no_grad(model):
    """Model in eval mode produces deterministic outputs."""
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out1 = model(x)
        out2 = model(x)
    assert torch.equal(out1, out2)


# ---------------------------------------------------------------------------
# 2. Probability normalization
# ---------------------------------------------------------------------------

def test_softmax_probabilities_sum_to_one(model):
    x = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        probs = F.softmax(model(x), dim=1)
    sums = probs.sum(dim=1)
    assert torch.allclose(sums, torch.ones_like(sums), atol=1e-5)


def test_softmax_probabilities_in_range():
    logits = torch.tensor([[2.0, -1.0, 0.5, 3.0]])
    probs = F.softmax(logits, dim=1)[0] * 100
    assert probs.min() >= 0.0 and probs.max() <= 100.0
    assert probs.sum().item() == pytest.approx(100.0, abs=1e-4)


def test_engine_confidences_bounded(engine):
    """Every returned confidence is within [0, 1]."""
    img_bytes = (TEST_IMAGES / "Grape___healthy.jpg").read_bytes()
    result = engine.predict(img_bytes)
    for pred in result["top_predictions"]:
        assert 0.0 <= pred["confidence"] <= 1.0
    assert 0.0 <= result["healthy_confidence"] <= 1.0
    assert result["top_confidence"] == pytest.approx(
        result["top_predictions"][0]["confidence"]
    )


# ---------------------------------------------------------------------------
# 3. Preprocessing pipeline
# ---------------------------------------------------------------------------

def test_inference_transform_shape_and_range():
    img = Image.new("RGB", (640, 480), (120, 80, 40))
    tensor = get_inference_transform()(img)
    assert tensor.shape == (3, 224, 224)
    # Normalized values should be finite floats in a sane range
    assert torch.isfinite(tensor).all()
    assert tensor.min() > -3.0 and tensor.max() < 3.0


def _engine():
    """Engine instance for decode-path tests (no checkpoint needed)."""
    return InferenceEngine(checkpoint_path="unused.pt")


def _image_bytes(img: Image.Image, fmt="PNG") -> bytes:
    import io

    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def test_rgba_upload_decodes_to_rgb():
    """RGBA uploads are converted to RGB before normalization (4ch would crash)."""
    img = Image.new("RGBA", (100, 100), (255, 0, 0, 128))
    decoded = _engine()._decode_image(_image_bytes(img))
    assert decoded.mode == "RGB"
    tensor = get_inference_transform()(decoded)
    assert tensor.shape == (3, 224, 224)


def test_grayscale_upload_decodes_to_rgb():
    img = Image.new("L", (100, 100), 128)
    decoded = _engine()._decode_image(_image_bytes(img, "PNG"))
    assert decoded.mode == "RGB"
    tensor = get_inference_transform()(decoded)
    assert tensor.shape == (3, 224, 224)
    # Pre-normalization channels are identical for grayscale input
    raw = get_inference_transform().transforms[-2](decoded)  # ToTensor step
    assert torch.allclose(raw[0], raw[1]) and torch.allclose(raw[1], raw[2])


def test_train_and_val_transforms_shape():
    img = Image.new("RGB", (300, 200), (10, 200, 90))
    assert get_train_transforms()(img).shape == (3, 224, 224)
    assert get_val_transforms()(img).shape == (3, 224, 224)


def test_engine_rejects_invalid_bytes(engine):
    from app.services.inference import InvalidImageError

    with pytest.raises(InvalidImageError):
        engine.predict(b"this is not an image")


# ---------------------------------------------------------------------------
# 4. Known-sample accuracy
# ---------------------------------------------------------------------------

# filename stem == ground-truth class label
KNOWN_SAMPLES = [
    "Tomato___Early_blight.jpg",
    "Apple___Apple_scab.jpg",
    "Potato___Late_blight.png",
    "Corn___Common_rust.jpg",
    "Grape___healthy.jpg",
    "Background_without_leaves.jpg",
]


@pytest.mark.parametrize("filename", KNOWN_SAMPLES)
def test_known_sample_top1(engine, filename):
    """Top-1 prediction must match the ground-truth label encoded in the filename."""
    expected = Path(filename).stem
    img_bytes = (TEST_IMAGES / filename).read_bytes()
    result = engine.predict(img_bytes)
    assert result["top_label"] == expected, (
        f"{filename}: predicted {result['top_label']} "
        f"({result['top_confidence']:.2%}), expected {expected}"
    )


def test_known_sample_min_confidence(engine):
    """Known dataset samples should exceed the low-confidence threshold."""
    for filename in KNOWN_SAMPLES[:5]:  # exclude background class
        img_bytes = (TEST_IMAGES / filename).read_bytes()
        result = engine.predict(img_bytes)
        assert result["top_confidence"] >= 0.40, (
            f"{filename}: confidence {result['top_confidence']:.2%} too low"
        )
