"""Build a small, attributed YOLO dataset from Open Images bounding boxes."""

import argparse
import csv
import io
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from PIL import Image, ImageOps

CLASSES = {"/m/014j1m": 0, "/m/061_f": 1}
NAMES = ("apple", "pear")


def load_candidates(reference):
    groups = defaultdict(list)
    for subset in ("validation", "test"):
        boxes = defaultdict(list)
        ambiguous = set()
        with (reference / f"{subset}-bbox.csv").open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                label = CLASSES.get(row["LabelName"])
                if label is None:
                    continue
                if row["IsGroupOf"] == "1" or row["IsDepiction"] == "1":
                    ambiguous.add(row["ImageID"])
                    continue
                left, right, top, bottom = (float(row[key]) for key in ("XMin", "XMax", "YMin", "YMax"))
                if 0 <= left < right <= 1 and 0 <= top < bottom <= 1:
                    boxes[row["ImageID"]].append((label, left, right, top, bottom))
        with (reference / f"{subset}-images.csv").open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                identifier = row["ImageID"]
                if identifier not in boxes or identifier in ambiguous:
                    continue
                if row["Rotation"] not in ("", "0", "0.0") or "/licenses/by/" not in row["License"]:
                    continue
                annotations = boxes[identifier]
                key = tuple(sorted({box[0] for box in annotations}))
                groups[key].append((subset, row, annotations))
    return groups


def acquire(candidate, staging):
    subset, row, boxes = candidate
    identifier = row["ImageID"]
    destination = staging / f"{identifier}.jpg"
    url = f"https://open-images-dataset.s3.amazonaws.com/{subset}/{identifier}.jpg"
    try:
        if not destination.exists():
            with urlopen(url, timeout=14) as response:
                payload = response.read(24 * 1024 * 1024 + 1)
            if len(payload) > 24 * 1024 * 1024:
                raise ValueError("photo is larger than 24 MiB")
            with Image.open(io.BytesIO(payload)) as original:
                image = ImageOps.exif_transpose(original).convert("RGB")
                image.thumbnail((960, 960), Image.Resampling.LANCZOS)
                image.save(destination, quality=91)
        return destination, row, boxes
    except (OSError, ValueError) as error:
        print(f"Skip {identifier}: {type(error).__name__}", flush=True)
        return None


def build(reference, dataset):
    groups = load_candidates(reference)
    staging = reference / "photos"
    staging.mkdir(exist_ok=True)
    dataset.mkdir(parents=True, exist_ok=True)
    rng = random.Random(23)
    rows = []
    for labels, limit in [((0,), 38), ((1,), 38), ((0, 1), 8)]:
        candidates = groups[labels]
        rng.shuffle(candidates)
        print(f"Candidates {labels}: {len(candidates)}", flush=True)
        with ThreadPoolExecutor(max_workers=12) as pool:
            fetched = [record for record in pool.map(lambda candidate: acquire(candidate, staging), candidates[:limit + 8]) if record][:limit]
        if not fetched:
            continue
        count = len(fetched)
        test_count = max(1, round(0.16 * count)) if count > 2 else 1
        val_count = max(1, round(0.16 * count)) if count > 2 else 0
        for index, (photo, metadata, boxes) in enumerate(fetched):
            split = "test" if index < test_count else "val" if index < test_count + val_count else "train"
            images = dataset / "images" / split
            targets = dataset / "labels" / split
            images.mkdir(parents=True, exist_ok=True)
            targets.mkdir(parents=True, exist_ok=True)
            (images / photo.name).write_bytes(photo.read_bytes())
            lines = []
            for label, left, right, top, bottom in boxes:
                coords = ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)
                lines.append(f"{label} " + " ".join(f"{value:.8f}" for value in coords))
            (targets / f"{photo.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            rows.append({"file": photo.name, "split": split, "classes": [NAMES[label] for label in labels],
                         "boxes": len(boxes), "author": metadata["Author"], "title": metadata["Title"],
                         "url": metadata["OriginalLandingURL"], "license": metadata["License"]})
    for split in ("train", "val", "test"):
        counts = {name: sum(row["split"] == split and name in row["classes"] for row in rows) for name in NAMES}
        if not all(counts.values()):
            raise RuntimeError(f"Both classes must be represented in {split}: {counts}")
        print(split, counts, flush=True)
    if any(sum(name in row["classes"] for row in rows) < 20 for name in NAMES):
        raise RuntimeError("The dataset must contain at least 20 images per class.")
    (dataset / "data.yaml").write_text('path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: apple\n  1: pear\n', encoding="utf-8")
    (dataset / "sources.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Built {len(rows)} distinct images.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("dataset"))
    arguments = parser.parse_args()
    build(arguments.reference, arguments.output)
