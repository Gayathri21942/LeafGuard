"""PyTorch inference engine.

Loads the trained EfficientNet-B0 checkpoint once at startup and serves
top-k predictions for uploaded leaf images.
"""

from io import BytesIO
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError

from model.model import build_model
from model.preprocess import get_inference_transform


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is requested before a checkpoint is loaded."""


class InvalidImageError(ValueError):
    """Raised when the uploaded bytes are not a decodable image."""


class InferenceEngine:
    def __init__(
        self,
        checkpoint_path: str | Path,
        device: str = "auto",
        top_k: int = 3,
        min_confidence: float = 0.60,
        healthy_margin: float = 0.15,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.top_k = top_k
        self.min_confidence = min_confidence
        self.healthy_margin = healthy_margin
        self.transform = get_inference_transform()
        self._model: nn.Module | None = None
        self._class_names: list[str] = []
        self.device = self._resolve_device(device)

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    @property
    def model_loaded(self) -> bool:
        return self._model is not None

    @property
    def class_names(self) -> list[str]:
        return self._class_names

    def load(self) -> None:
        """Load checkpoint weights onto the configured device."""
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found at {self.checkpoint_path}. "
                "Train a model or download weights first."
            )

        checkpoint = torch.load(
            self.checkpoint_path, map_location=self.device, weights_only=False
        )
        self._class_names = list(checkpoint["class_names"])

        model = build_model(num_classes=len(self._class_names), pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device).eval()
        self._model = model

    def _decode_image(self, image_bytes: bytes) -> Image.Image:
        try:
            image = Image.open(BytesIO(image_bytes))
            image.load()
        except (UnidentifiedImageError, OSError) as exc:
            raise InvalidImageError("Uploaded file is not a valid image.") from exc
        return image.convert("RGB")

    @staticmethod
    def _is_healthy_label(label: str) -> bool:
        return "healthy" in label.lower()

    @staticmethod
    def _is_background_label(label: str) -> bool:
        return "background" in label.lower()

    def predict(self, image_bytes: bytes) -> dict:
        """Run inference on raw image bytes.

        Returns a dict with top-k predictions, healthy-vs-diseased confidence,
        and a low-confidence flag for unclear/non-leaf images.
        """
        if self._model is None:
            raise ModelNotLoadedError("Model checkpoint has not been loaded.")

        image = self._decode_image(image_bytes)
        tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self._model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu()

        k = min(self.top_k, len(self._class_names))
        top_probs, top_idx = torch.topk(probs, k=k)

        top_predictions = [
            {
                "rank": rank + 1,
                "class_index": int(idx),
                "label": self._class_names[int(idx)],
                "confidence": float(prob),
            }
            for rank, (prob, idx) in enumerate(zip(top_probs.tolist(), top_idx.tolist()))
        ]

        healthy_confidence = float(
            sum(
                float(probs[i])
                for i, name in enumerate(self._class_names)
                if self._is_healthy_label(name)
            )
        )
        background_confidence = float(
            sum(
                float(probs[i])
                for i, name in enumerate(self._class_names)
                if self._is_background_label(name)
            )
        )

        top = top_predictions[0]
        top_is_healthy = self._is_healthy_label(top["label"])
        top_is_background = self._is_background_label(top["label"])

        # Warn when the image is probably not a clear leaf: either the model is
        # unsure overall, the background class wins, or "healthy" nearly matches
        # a diseased prediction.
        ambiguous = abs(top["confidence"] - healthy_confidence) < self.healthy_margin
        low_confidence = (
            top_is_background
            or top["confidence"] < self.min_confidence
            or (not top_is_healthy and healthy_confidence > top["confidence"] * 0.8)
        )

        warning = None
        if top_is_background:
            warning = (
                "No plant leaf detected in this image. Please upload a clear photo "
                "of a single leaf in daylight."
            )
        elif low_confidence:
            warning = (
                "Low confidence prediction. The image may be blurry, poorly lit, "
                "or may not contain a clear leaf. Please retake the photo in good "
                "daylight with the leaf filling the frame."
            )
        elif ambiguous and not top_is_healthy:
            warning = (
                "The model is torn between healthy and diseased classes. "
                "Verify the diagnosis with a closer, well-lit photo of the leaf."
            )

        return {
            "top_predictions": top_predictions,
            "top_label": top["label"],
            "top_confidence": top["confidence"],
            "healthy_confidence": healthy_confidence,
            "is_healthy_prediction": top_is_healthy,
            "low_confidence": low_confidence,
            "warning": warning,
        }
