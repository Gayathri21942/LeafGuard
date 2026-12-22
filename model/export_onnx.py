"""Export the trained EfficientNet-B0 checkpoint to ONNX format.

Usage:
    python -m model.export_onnx --checkpoint checkpoints/leafguard.pt \
        --output checkpoints/leafguard.onnx
"""

import argparse

import torch

from model.model import build_model


def export(checkpoint_path: str, output_path: str) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    class_names = list(checkpoint["class_names"])

    model = build_model(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dummy = torch.randn(1, 3, 224, 224)
    torch.onnx.export(
        model,
        dummy,
        output_path,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    print(f"Exported {len(class_names)}-class model to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/leafguard.pt")
    parser.add_argument("--output", default="checkpoints/leafguard.onnx")
    args = parser.parse_args()
    export(args.checkpoint, args.output)
