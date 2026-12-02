"""Evaluate the saved classifier once on the held-out ImageFolder test split."""

import argparse
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/image_classifier.pth"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    classes = checkpoint["classes"]
    dataset = datasets.ImageFolder(args.data / "test", transform=transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]))
    if dataset.classes != classes:
        raise ValueError(f"Test class order {dataset.classes} does not match checkpoint {classes}")
    if not dataset:
        raise ValueError("Test split is empty")

    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    records = []
    with torch.inference_mode():
        for images, labels in loader:
            probabilities = model(images).softmax(dim=1)
            scores, predictions = probabilities.max(dim=1)
            for (path, true_index), pred_index, score in zip(
                    [dataset.samples[i] for i in range(len(records), len(records) + len(labels))],
                    predictions.tolist(), scores.tolist()):
                true_index = true_index
                records.append({
                    "image": path,
                    "true_label": classes[true_index],
                    "predicted_label": classes[pred_index],
                    "confidence": score,
                    "correct": classes[true_index] == classes[pred_index],
                })

    matrix = [[0 for _ in classes] for _ in classes]
    for row in records:
        matrix[classes.index(row["true_label"])][classes.index(row["predicted_label"])] += 1
    per_class = {}
    for i, label in enumerate(classes):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted = sum(matrix[j][i] for j in range(len(classes)))
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"support": support, "precision": precision, "recall": recall, "f1": f1}

    count = len(records)
    accuracy = sum(row["correct"] for row in records) / count
    macro_precision = sum(v["precision"] for v in per_class.values()) / len(classes)
    macro_recall = sum(v["recall"] for v in per_class.values()) / len(classes)
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(classes)
    metrics = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch_selected_by_validation": checkpoint.get("epoch"),
        "checkpoint_validation_accuracy": checkpoint.get("val_accuracy"),
        "test_images": count,
        "correct": sum(row["correct"] for row in records),
        "errors": sum(not row["correct"] for row in records),
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "per_class": per_class,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "test-metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with (args.output_dir / "test-predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    with (args.output_dir / "test-confusion-matrix.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\predicted", *classes])
        for label, row in zip(classes, matrix):
            writer.writerow([label, *row])

    print(f"Test images: {count}; correct: {metrics['correct']}; errors: {metrics['errors']}")
    print(f"Accuracy={accuracy:.4f}; macro_precision={macro_precision:.4f}; "
          f"macro_recall={macro_recall:.4f}; macro_f1={macro_f1:.4f}")
    print(f"Saved metrics and predictions under {args.output_dir}")


if __name__ == "__main__":
    main()
