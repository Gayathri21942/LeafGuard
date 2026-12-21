"""CLI inference for LeafGuard.

Usage:
    python -m model.predict --checkpoint checkpoints/leafguard.pt path/to/leaf.jpg
"""

import argparse

import torch
from PIL import Image

from model.model import build_model
from model.preprocess import get_inference_transform


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict disease from a leaf image")
    parser.add_argument("image", help="Path to leaf image")
    parser.add_argument("--checkpoint", default="checkpoints/leafguard.pt")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    class_names = checkpoint["class_names"]

    model = build_model(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    image = Image.open(args.image).convert("RGB")
    tensor = get_inference_transform()(image).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
        top_probs, top_idx = torch.topk(probs, k=min(args.top_k, len(class_names)))

    for prob, idx in zip(top_probs.tolist(), top_idx.tolist()):
        print(f"{class_names[idx]:<55} {prob * 100:5.2f}%")


if __name__ == "__main__":
    main()
