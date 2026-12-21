"""Evaluate a trained LeafGuard checkpoint on a validation directory.

Usage:
    python -m model.evaluate --checkpoint checkpoints/leafguard.pt --data-dir path/to/val

Expects ``data-dir`` to contain class subfolders (same layout as training).
"""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from model.model import build_model
from model.preprocess import get_val_transforms


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LeafGuard checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    class_names = checkpoint["class_names"]
    model = build_model(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    dataset = ImageFolder(root=args.data_dir, transform=get_val_transforms())
    if dataset.classes != class_names:
        print("Warning: dataset classes differ from checkpoint class_names")

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            preds = model(images).argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

    try:
        from sklearn.metrics import classification_report, confusion_matrix

        print(classification_report(all_labels, all_preds, target_names=dataset.classes,
                                    digits=4, zero_division=0))
        print("Confusion matrix:")
        print(confusion_matrix(all_labels, all_preds))
    except ImportError:
        correct = sum(p == l for p, l in zip(all_preds, all_labels))
        print(f"Accuracy: {correct / len(all_labels):.4f} ({correct}/{len(all_labels)})")
        print("Install scikit-learn for per-class metrics and confusion matrix.")


if __name__ == "__main__":
    main()
