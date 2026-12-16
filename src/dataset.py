"""Audit the read-only export and remap YOLO labels."""
from collections import Counter
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
import json
import math

import cv2
import pandas as pd

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
Box = tuple[int, float, float, float, float]


@dataclass(frozen=True)
class Sample:
    id: str
    image: Path
    digest: str
    boxes: tuple[Box, ...]
    status: str
    group: str = ""


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n")
    temporary.replace(path)


def images_at(root):
    return sorted(p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def audit(conf, output):
    root = Path(conf["raw_path"])
    paths = images_at(root / "images")
    if not paths:
        raise FileNotFoundError(f"No YOLO images in {root / 'images'}")
    rows, issues = [], []
    paired = set()
    negatives = set(conf["confirmed_negatives"])
    collisions = Counter(p.stem.casefold() for p in paths)
    expected = tuple(conf["expected_size"])
    for path in paths:
        relative = path.relative_to(root / "images")
        label = (root / "labels" / relative).with_suffix(".txt")
        paired.add(label)

        def issue(kind, detail="", action="report"):
            issues.append(dict(image=relative.as_posix(), kind=kind, detail=detail, action=action))

        if collisions[path.stem.casefold()] > 1:
            issue("name_collision")
        image = cv2.imread(str(path))
        if image is None:
            issue("unreadable_image", action="exclude")
            continue
        if image.shape[1::-1] != expected:
            issue("unexpected_resolution", str(image.shape[1::-1]))
        boxes = []
        invalid = False
        exists = label.exists()
        try:
            lines = label.read_text().splitlines() if exists else []
        except (UnicodeError, OSError) as exc:
            issue("unreadable_label", str(exc), "exclude")
            continue
        seen = set()
        for index, line in enumerate(lines, 1):
            if not line.strip():
                continue
            try:
                cls, *coords = line.split()
                cls = int(cls)
                x, y, w, h = map(float, coords)
                if not 0 <= cls < 11 or not all(math.isfinite(v) for v in (x, y, w, h)):
                    raise ValueError("invalid class or nonfinite coordinate")
                if w <= 0 or h <= 0:
                    raise ValueError("nonpositive area")
                edges = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
                if min(edges) < -1e-5 or max(edges) > 1 + 1e-5:
                    raise ValueError("out of bounds")
                if min(edges) < 0 or max(edges) > 1:
                    a, b, c, d = (min(1, max(0, v)) for v in edges)
                    x, y, w, h = (a + c) / 2, (b + d) / 2, c - a, d - b
                    issue("rounding_overflow", index, "clip")
                if w <= 0 or h <= 0:
                    raise ValueError("nonpositive clipped area")
                box = cls, x, y, w, h
                if box in seen:
                    issue("exact_label_duplicate", index, "drop_duplicate")
                seen.add(box)
                boxes.append(box)
            except ValueError as exc:
                issue("invalid_label", f"{index}: {exc}", "exclude")
                invalid = True
        if invalid:
            continue
        status = "positive"
        if not boxes:
            issue("empty_label" if exists else "missing_label")
            status = "negative" if relative.as_posix() in negatives else "unverified"
        content = digest(path)
        key = sha256(f"{relative.as_posix()}:{content}".encode()).hexdigest()[:24]
        rows.append(Sample(key, path, content, tuple(boxes), status))
    for label in sorted(set((root / "labels").rglob("*.txt")) - paired):
        issues.append(dict(image=str(label), kind="orphan_label", detail="", action="report"))
    pd.DataFrame(issues, columns=["image", "kind", "detail", "action"]).to_csv(output / "audit.csv", index=False)
    if not any(row.boxes for row in rows):
        raise ValueError("The audit found no usable annotated images")
    return rows, pd.DataFrame(issues)


def remap(samples, config, output):
    mapping = config["mapping"]
    before, after = Counter(), Counter()
    result = []
    for row in samples:
        before.update(box[0] for box in row.boxes)
        boxes = tuple(sorted({(mapping[c], *coords) for c, *coords in row.boxes if mapping[c] is not None}))
        after.update(box[0] for box in boxes)
        status = "excluded_classes" if row.boxes and not boxes else row.status
        result.append(replace(row, boxes=boxes, status=status))
    save_json(output / "class_mapping.json", config)
    pd.DataFrame({"source_id": range(len(mapping)), "target_id": mapping,
                  "source_boxes": [before[i] for i in range(len(mapping))]}).to_csv(output / "classes_before.csv", index=False)
    pd.DataFrame({"class": config["names"], "boxes": [after[i] for i in range(len(config["names"]))]}).to_csv(
        output / "classes_after.csv", index=False)
    return result


def corners(boxes):
    import numpy as np
    yolo = np.asarray(boxes, dtype=float).reshape(-1, 5)
    c, x, y, w, h = yolo.T
    return np.column_stack((c, x-w/2, y-h/2, x+w/2, y+h/2))
