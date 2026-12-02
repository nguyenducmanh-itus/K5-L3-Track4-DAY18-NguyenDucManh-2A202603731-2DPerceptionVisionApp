"""Fine-tune MobileNetV3-small on an ImageFolder dataset."""

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("models/image_classifier.pth"))
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), normalize,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), normalize,
    ])
    train_set = datasets.ImageFolder(args.data / "train", transform=train_tf)
    val_set = datasets.ImageFolder(args.data / "val", transform=eval_tf)
    if train_set.classes != val_set.classes:
        raise ValueError("Train và val phải có cùng các thư mục lớp, với tên giống hệt nhau.")
    if len(train_set.classes) < 2:
        raise ValueError("Cần ít nhất hai lớp ảnh để phân loại.")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(train_set.classes))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = correct = count = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.size(0)

        model.eval()
        val_correct = val_count = 0
        with torch.inference_mode():
            for images, labels in val_loader:
                logits = model(images.to(device))
                val_correct += (logits.argmax(1).cpu() == labels).sum().item()
                val_count += labels.size(0)
        train_loss = loss_sum / max(count, 1)
        train_acc = correct / max(count, 1)
        val_acc = val_correct / max(val_count, 1)
        row = {"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc, "val_accuracy": val_acc}
        history.append(row)
        print(json.dumps(row))
        if val_acc > best_accuracy:
            best_accuracy = val_acc
            torch.save({"state_dict": model.cpu().state_dict(), "classes": train_set.classes,
                        "image_size": 224, "epoch": epoch, "val_accuracy": val_acc}, args.output)
            model.to(device)

    log_path = args.output.with_suffix(".history.json")
    log_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Best val accuracy: {best_accuracy:.4f}; checkpoint: {args.output}; log: {log_path}")


if __name__ == "__main__":
    main()
