"""Create reproducible, class-stratified train/val/test copies of ImageFolder data."""

import argparse
import csv
import random
import shutil
from pathlib import Path


SPLITS = ("train", "val", "test")
RATIOS = (0.70, 0.15, 0.15)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def split_counts(total: int) -> tuple[int, int, int]:
    counts = [int(total * ratio) for ratio in RATIOS]
    # Distribute rounding remainder by largest fractional remainder.
    order = sorted(range(3), key=lambda i: total * RATIOS[i] - counts[i], reverse=True)
    for i in order[: total - sum(counts)]:
        counts[i] += 1
    return tuple(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/Wonders of World"))
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="Replace existing train/val/test folders")
    args = parser.parse_args()

    source = args.source.resolve()
    output = args.output.resolve()
    if not source.is_dir():
        raise SystemExit(f"Source folder does not exist: {source}")
    if source in [output / split for split in SPLITS]:
        raise SystemExit("Source folder cannot be one of the output split folders.")

    classes = sorted(p for p in source.iterdir() if p.is_dir())
    if not classes:
        raise SystemExit(f"No class folders found in {source}")
    targets = [output / split for split in SPLITS]
    existing = [p for p in targets if p.exists()]
    if existing and not args.force:
        names = ", ".join(str(p) for p in existing)
        raise SystemExit(f"Output already exists: {names}. Use --force to replace split folders.")
    if existing:
        for path in existing:
            if path.resolve() == source or source in path.resolve().parents:
                raise SystemExit(f"Refusing to delete a split folder containing the source: {path}")
            shutil.rmtree(path)

    rng = random.Random(args.seed)
    summary = []
    for class_dir in classes:
        images = sorted(p for p in class_dir.rglob("*")
                        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if len(images) < 3:
            raise SystemExit(f"Class {class_dir.name} needs at least 3 images; found {len(images)}")
        rng.shuffle(images)
        counts = split_counts(len(images))
        if min(counts) == 0:
            raise SystemExit(f"Class {class_dir.name} is too small for all three splits")
        start = 0
        for split, count in zip(SPLITS, counts):
            destination = output / split / class_dir.name
            destination.mkdir(parents=True, exist_ok=True)
            for image in images[start:start + count]:
                shutil.copy2(image, destination / image.name)
            start += count
        summary.append((class_dir.name, len(images), *counts))

    report_path = output / "split_summary.csv"
    with report_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("class", "total", "train", "val", "test"))
        writer.writerows(summary)
        writer.writerow(("TOTAL", *(sum(row[i] for row in summary) for i in range(1, 5))))
    print(f"Created split folders under {output} (seed={args.seed})")
    print(f"Per-class counts: {report_path}")


if __name__ == "__main__":
    main()
