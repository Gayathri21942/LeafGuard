"""Fine-tune EfficientNet-B0 on the PlantVillage dataset.

Usage:
    python -m model.train --data-dir path/to/PlantVillage --output checkpoints/leafguard.pt

Expects ``data-dir`` to contain one folder per class (e.g. ``Apple___Apple_scab``).
A stratified train/val split is performed automatically.
"""

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder

from model.model import build_model
from model.preprocess import get_train_transforms, get_val_transforms


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def stratified_split(dataset: ImageFolder, val_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    """Return stratified train/val index lists preserving class ratios."""
    rng = random.Random(seed)
    indices_by_class: dict[int, list[int]] = {}
    for idx, (_, label) in enumerate(dataset.samples):
        indices_by_class.setdefault(label, []).append(idx)

    train_idx, val_idx = [], []
    for label in sorted(indices_by_class):
        idxs = indices_by_class[label]
        rng.shuffle(idxs)
        n_val = max(1, int(len(idxs) * val_ratio))
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total if total else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LeafGuard disease classifier")
    parser.add_argument("--data-dir", required=True, help="Path to PlantVillage image folders")
    parser.add_argument("--output", default="checkpoints/leafguard.pt")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze-backbone", action="store_true",
                        help="Freeze backbone and train only the classifier head")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    data_dir = Path(args.data_dir)
    full_dataset = ImageFolder(root=str(data_dir), transform=get_train_transforms())
    val_dataset = ImageFolder(root=str(data_dir), transform=get_val_transforms())

    train_idx, val_idx = stratified_split(full_dataset, args.val_ratio, args.seed)
    train_loader = DataLoader(
        Subset(full_dataset, train_idx),
        batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True,
    )
    val_loader = DataLoader(
        Subset(val_dataset, val_idx),
        batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True,
    )

    class_names = full_dataset.classes
    print(f"{len(class_names)} classes, {len(train_idx)} train / {len(val_idx)} val images")

    model = build_model(num_classes=len(class_names), pretrained=True).to(device)

    if args.freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith("classifier"):
                param.requires_grad = False

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.lr, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_acc = 0.0
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss, running_correct, running_total = 0.0, 0, 0
        start = time.time()

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            running_correct += (logits.argmax(dim=1) == labels).sum().item()
            running_total += images.size(0)

        scheduler.step()
        train_acc = running_correct / running_total
        val_acc = evaluate(model, val_loader, device)
        elapsed = time.time() - start

        print(
            f"Epoch {epoch:02d}/{args.epochs} | loss {running_loss / running_total:.4f} | "
            f"train {train_acc:.4f} | val {val_acc:.4f} | {elapsed:.0f}s"
        )

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "num_classes": len(class_names),
                    "val_accuracy": val_acc,
                },
                out_path,
            )
            print(f"  -> saved new best checkpoint to {out_path}")

    # Persist class names alongside checkpoints for the inference service.
    names_path = out_path.with_suffix(".classes.json")
    names_path.write_text(json.dumps(class_names, indent=2))
    print(f"Done. Best val accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()
