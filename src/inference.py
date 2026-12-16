from time import perf_counter

import cv2
import numpy as np
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO

from .tiling import crop_tile, windows


class Detector:
    def __init__(self, weights, device, experiment, config, *, refine_tiles=True):
        self.model = YOLO(str(weights))
        self.device = device
        self.size = experiment.get("imgsz", 640)
        self.tiled = experiment.get("tiled", False)
        self.tiles = config["tiling"]
        self.evaluation = config["evaluation"]
        self.refine_iou = config.get("inference", {}).get("tiled_refine_iou") if refine_tiles else None

    def predict_many(self, images):
        return self.model.predict(images, imgsz=self.size, device=self.device, rect=False, verbose=False,
                                  conf=self.evaluation["raw_confidence"], iou=self.evaluation["nms_iou"],
                                  max_det=300)

    def predict(self, image):
        h, w = image.shape[:2]
        regions = windows(w, h, self.tiles["size"], self.tiles["overlap"]) if self.tiled else [(0, 0, w, h)]
        if self.tiled and self.tiles["include_full"] and (0, 0, w, h) not in regions:
            regions.append((0, 0, w, h))
        inputs = [crop_tile(image, region, self.tiles["size"]) for region in regions] if self.tiled else [image]
        results = self.predict_many(inputs)
        arrays = []
        for result, (a, b, c, d) in zip(results, regions):
            values = result.boxes.data.detach().cpu().numpy().copy()
            values[:, :4] += [a, b, a, b]
            values[:, [0, 2]] = np.clip(values[:, [0, 2]], a, c)
            values[:, [1, 3]] = np.clip(values[:, [1, 3]], b, d)
            arrays.append(values[(values[:, 2] > values[:, 0]) & (values[:, 3] > values[:, 1])])
        detections = np.concatenate(arrays)
        if self.tiled and len(detections):
            values = torch.from_numpy(detections)
            keep = batched_nms(values[:, :4].contiguous(), values[:, 4].contiguous(), values[:, 5],
                               self.evaluation["nms_iou"])[:300]
            if self.refine_iou is not None:
                merged = values[keep]
                remaining = batched_nms(merged[:, :4].contiguous(), merged[:, 4].contiguous(),
                                        merged[:, 5], self.refine_iou)
                keep = keep[remaining]
            detections = detections[keep.numpy()]
        detections[:, :4] /= [w, h, w, h]
        return detections[:, [5, 0, 1, 2, 3, 4]].tolist()

    def corpus(self, samples):
        return {s.id: self.predict(cv2.imread(str(s.image))) for s in samples}

    def median_latency_ms(self, samples):
        imgs = [cv2.imread(str(s.image)) for s in samples]
        uses_cuda = self.device != "cpu" and torch.cuda.is_available()

        def synchronize():
            if uses_cuda:
                torch.cuda.synchronize()

        for image in imgs[:3]:
            self.predict(image)
        times = []
        for image in imgs:
            synchronize()
            start = perf_counter()
            self.predict(image)
            synchronize()
            times.append((perf_counter()-start)*1000)
        return float(np.median(times))
