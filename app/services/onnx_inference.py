"""ONNX Runtime inference engine — PyTorch-free deployment path.

Loads checkpoints/leafguard.onnx and serves the same predict() contract as
app.services.inference.InferenceEngine, but with a fraction of the memory
footprint (no torch/torchvision import). Used automatically when the .onnx
file is present; set INFERENCE_BACKEND=torch to force the PyTorch engine.
"""

import json
import os
from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

from app.services.engine_errors import InvalidImageError, ModelNotLoadedError

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
INPUT_SIZE = 224


class OnnxInferenceEngine:
    def __init__(
        self,
        onnx_path: str | Path,
        class_names_path: str | Path | None = None,
        top_k: int = 3,
        min_confidence: float = 0.60,
        healthy_margin: float = 0.15,
    ):
        self.onnx_path = Path(onnx_path)
        self.top_k = top_k
        self.min_confidence = min_confidence
        self.healthy_margin = healthy_margin
        self._session: ort.InferenceSession | None = None
        self._input_name = "image"
        self._class_names: list[str] = []
        self._class_names_path = (
            Path(class_names_path)
            if class_names_path
            else self.onnx_path.with_name("class_names.json")
        )
        self.device = "cpu (onnxruntime)"

    @property
    def model_loaded(self) -> bool:
        return self._session is not None

    @property
    def class_names(self) -> list[str]:
        return self._class_names

    def load(self) -> None:
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {self.onnx_path}")
        if not self._class_names_path.exists():
            raise FileNotFoundError(
                f"Class names not found at {self._class_names_path}"
            )
        self._class_names = json.loads(self._class_names_path.read_text())
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("ORT_THREADS", "2"))
        self._session = ort.InferenceSession(
            str(self.onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name

    def _decode_image(self, image_bytes: bytes) -> Image.Image:
        try:
            image = Image.open(BytesIO(image_bytes))
            image.load()
        except (UnidentifiedImageError, OSError) as exc:
            raise InvalidImageError("Uploaded file is not a valid image.") from exc
        return image.convert("RGB")

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        """Match torchvision Resize(224,224) + ToTensor + ImageNet Normalize."""
        image = image.resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
        arr = np.asarray(image, dtype=np.float32) / 255.0  # HWC
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        return arr.transpose(2, 0, 1)[np.newaxis, ...]  # NCHW float32

    @staticmethod
    def _is_healthy_label(label: str) -> bool:
        return "healthy" in label.lower()

    @staticmethod
    def _is_background_label(label: str) -> bool:
        return "background" in label.lower()

    def predict(self, image_bytes: bytes) -> dict:
        if self._session is None:
            raise ModelNotLoadedError("Model checkpoint has not been loaded.")

        image = self._decode_image(image_bytes)
        tensor = self._preprocess(image)
        logits = self._session.run(None, {self._input_name: tensor})[0][0]
        logits = logits - logits.max()  # numerical stability
        probs = np.exp(logits)
        probs = probs / probs.sum()

        k = min(self.top_k, len(self._class_names))
        top_idx = np.argsort(probs)[::-1][:k]

        top_predictions = [
            {
                "rank": rank + 1,
                "class_index": int(idx),
                "label": self._class_names[int(idx)],
                "confidence": float(probs[int(idx)]),
            }
            for rank, idx in enumerate(top_idx)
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
