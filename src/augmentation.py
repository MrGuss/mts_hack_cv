"""Generate controlled perturbations from split-local source images."""
from collections import defaultdict
from pathlib import Path

import albumentations as A
import cv2
import numpy as np

from .dataset import corners, digest, images_at
from .preprocessing import cached_transform

AUGMENTATION_KEYS = (
    "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective",
    "fliplr", "flipud", "mosaic", "mixup", "cutmix", "copy_paste", "close_mosaic", "bgr", "erasing",
)


def preview(image, boxes, seed, profile):
    pipeline = A.Compose([
        A.Affine(scale=(1-profile["scale"], 1+profile["scale"]),
                 translate_percent=(-profile["translate"], profile["translate"]),
                 rotate=(-profile["degrees"], profile["degrees"]), shear=(-profile["shear"], profile["shear"]),
                 p=1),
        A.HorizontalFlip(p=profile["fliplr"]),
        A.HueSaturationValue(hue_shift_limit=round(profile["hsv_h"]*180),
                             sat_shift_limit=round(profile["hsv_s"]*255),
                             val_shift_limit=round(profile["hsv_v"]*255), p=1),
    ], bbox_params=A.BboxParams(format="yolo", clip=True, min_visibility=.5, label_fields=["classes"]), seed=seed)
    result = pipeline(image=image, bboxes=[b[1:] for b in boxes], classes=[b[0] for b in boxes])
    yield result["image"], [(int(c), *map(float, b)) for c, b in zip(result["classes"], result["bboxes"])], {}


def background_pool(folder, seed):
    pools = defaultdict(list)
    unique = {}
    for path in images_at(folder):
        checksum = digest(path)
        if checksum not in unique and cv2.imread(str(path)) is not None:
            unique[checksum] = path
    entries = sorted(unique.items())
    np.random.default_rng(seed).shuffle(entries)
    if len(entries) >= 3:
        for i, entry in enumerate(entries):
            pools[("test", "val", "train")[min(i, 2)]].append(entry)
    return pools


class BackgroundReplacer:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device
        self.model = None
        self.backgrounds = {}
        self.weights = Path(cfg["background"]["model"])
        if not self.weights.exists():
            from ultralytics import SAM
            self.weights.parent.mkdir(exist_ok=True, parents=True)
            self.model = SAM(str(self.weights))
        self.version = digest(self.weights)

    def mask(self, image, boxes):
        if self.model is None:
            from ultralytics import SAM
            self.model = SAM(str(self.weights))
        h, w = image.shape[:2]
        regions = corners(boxes)[:, 1:] * [w, h, w, h]
        if len(regions) == 0:
            return []
        union = [*np.min(regions[:, :2], axis=0), *np.max(regions[:, 2:], axis=0)]
        a, b, c, d = union
        pad_x, pad_y = .25*w, .25*h
        prompt = [max(0, a-pad_x), max(0, b-pad_y), min(w, c+pad_x), min(h, d+pad_y)]
        result = self.model.predict(image, bboxes=[prompt, *regions.tolist()], device=self.device, verbose=False)[0]
        if result.masks is None:
            return []
        mask = result.masks.data.bool().any(dim=0).cpu().numpy().astype("uint8")
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
        return [(mask.astype("uint8")*255, (), {"prompt": prompt})]

    def composite(self, sample, pool, namespace, seed):
        if not pool or not sample.boxes:
            return []
        background_digest, path = pool[seed % len(pool)]
        settings = self.cfg["background"]
        cache = self.cfg["data"]["cache_path"]
        reuse = self.cfg["execution"]["reuse_cache"]
        masks = cached_transform(sample, cache, f"{namespace}/sam", {"weights": self.version, **settings}, seed,
                                 lambda image, boxes, _: self.mask(image, boxes), reuse)
        if not masks:
            return []

        def transform(image, boxes, _):
            mask = cv2.imread(str(masks[0].image), cv2.IMREAD_GRAYSCALE) > 0
            area = mask.mean()
            if not settings["min_foreground_fraction"] <= area <= settings["max_foreground_fraction"]:
                return
            h, w = image.shape[:2]
            for _, x1, y1, x2, y2 in corners(boxes):
                region = mask[max(0, int(y1*h)):min(h, int(np.ceil(y2*h))),
                              max(0, int(x1*w)):min(w, int(np.ceil(x2*w)))]
                if not region.size or region.mean() < settings["min_box_coverage"]:
                    return
            size_key = background_digest, h, w
            if size_key not in self.backgrounds:
                source = cv2.imread(str(path))
                scale = max(w / source.shape[1], h / source.shape[0])
                resized = cv2.resize(source, (int(np.ceil(source.shape[1]*scale)), int(np.ceil(source.shape[0]*scale))))
                start_y, start_x = (resized.shape[0]-h)//2, (resized.shape[1]-w)//2
                self.backgrounds[size_key] = resized[start_y:start_y+h, start_x:start_x+w].copy()
            bg = self.backgrounds[size_key]
            boundary = cv2.morphologyEx(mask.astype("uint8"), cv2.MORPH_GRADIENT, np.ones((3, 3), "uint8")) > 0
            jump = np.abs(image[boundary].astype(float) - bg[boundary]).mean()
            if jump > settings["max_boundary_jump"]:
                return
            yield np.where(mask[:, :, None], image, bg), boxes, {
                "background": str(path), "mask": str(masks[0].image), "foreground_fraction": float(area),
                "mean_boundary_color_difference": float(jump),
            }
        return cached_transform(sample, cache, f"{namespace}/composite",
                                {"weights": self.version, "background_sha256": background_digest,
                                 "mask_sha256": masks[0].digest, **settings}, seed, transform, reuse)


def perturb(image, boxes, seed, name, profile):
    operations = []
    if name in {"lighting", "combined"}:
        operations.extend([A.RandomBrightnessContrast(brightness_limit=profile["brightness"],
                                                     contrast_limit=profile["contrast"], p=1),
                           A.RandomGamma(gamma_limit=tuple(profile["gamma"]), p=1)])
    if name in {"perspective", "combined"}:
        operations.append(A.Perspective(scale=tuple(profile["perspective"]), keep_size=True, p=1))
    if name in {"degradation", "combined"}:
        operations.extend([A.GaussianBlur(blur_limit=(3, 5), p=1), A.GaussNoise(std_range=(.04, .08), p=1),
                           A.ImageCompression(quality_range=tuple(profile["jpeg"]), p=1)])
    pipeline = A.ReplayCompose(operations, bbox_params=A.BboxParams(
        format="yolo", clip=True, min_visibility=profile["min_visibility"], label_fields=["classes"]))
    pipeline.set_random_seed(seed)
    result = pipeline(image=image, bboxes=[b[1:] for b in boxes], classes=[b[0] for b in boxes])
    updated = [(int(c), *map(float, b)) for c, b in zip(result["classes"], result["bboxes"])]
    if len(updated) == len(boxes):
        yield result["image"], updated, {"profile": name}
