"""Publish deterministic YOLO layouts and cache derived samples."""
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copy2

import cv2
import yaml

from .dataset import digest, save_json


def key_for(value):
    return sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:24]


def label_text(boxes):
    return "".join(f"{c} " + " ".join(f"{v:.10g}" for v in coords) + "\n" for c, *coords in boxes)


def materialize(root, partitions, names):
    key = key_for({k: [(s.id, s.digest, s.boxes) for s in v] for k, v in partitions.items()} | {"names": names})
    folder = Path(root) / key
    target = folder / "data.yaml"
    if target.exists():
        return target.resolve()
    for part, samples in partitions.items():
        images, labels = folder / "images" / part, folder / "labels" / part
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        for sample in samples:
            destination = images / f"{sample.id}{sample.image.suffix.lower()}"
            if not destination.is_symlink() and not destination.exists():
                try:
                    destination.symlink_to(os.path.relpath(sample.image.resolve(), images.resolve()))
                except OSError:
                    copy2(sample.image, destination)
            (labels / f"{sample.id}.txt").write_text(label_text(sample.boxes))
    config = {part: f"images/{part}" for part in partitions}
    config["names"] = names
    temp = target.with_suffix(".tmp")
    temp.write_text(yaml.safe_dump(config, allow_unicode=True))
    temp.replace(target)
    return target.resolve()


def cached_transform(sample, folder, namespace, parameters, seed, transform, reuse=True):
    provenance = dict(version=1, source=sample.id, source_sha256=sample.digest, labels=key_for(sample.boxes),
                      namespace=namespace, parameters=parameters, seed=seed)
    key = key_for(provenance)
    base = Path(folder) / namespace / key
    marker = base / "manifest.json"
    if marker.is_file() and reuse:
        info = json.loads(marker.read_text())
        if all((base / r["file"]).is_file() and (base / r["file"]).with_suffix(".txt").is_file()
               for r in info["outputs"]):
            return [replace(sample, id=r["id"], image=base / r["file"], digest=r["sha256"],
                            boxes=tuple(map(tuple, r["boxes"]))) for r in info["outputs"]]
    image = cv2.imread(str(sample.image))
    outputs = []
    base.mkdir(parents=True, exist_ok=True)
    for index, (pixels, boxes, metadata) in enumerate(transform(image, sample.boxes, seed)):
        identifier = f"{key}-{index}"
        path = base / f"{identifier}.png"
        temporary = base / f"{identifier}.tmp.png"
        if not cv2.imwrite(str(temporary), pixels):
            raise OSError(f"Cannot write {temporary}")
        temporary.replace(path)
        path.with_suffix(".txt").write_text(label_text(boxes))
        outputs.append(dict(id=identifier, file=path.name, sha256=digest(path), boxes=boxes, metadata=metadata))
    save_json(marker, provenance | {"outputs": outputs})
    return [replace(sample, id=r["id"], image=base / r["file"], digest=r["sha256"],
                    boxes=tuple(map(tuple, r["boxes"]))) for r in outputs]
