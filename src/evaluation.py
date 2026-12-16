from collections import defaultdict

import numpy as np
import pandas as pd
from ultralytics.utils.metrics import ap_per_class

from .dataset import corners


def overlaps(pred, gt):
    area = lambda b: np.prod(np.maximum(0, b[..., 2:] - b[..., :2]), axis=-1)
    a, b = pred[:, None, 1:5], gt[None, :, 1:5]
    intersection = np.prod(np.maximum(0, np.minimum(a[..., 2:], b[..., 2:]) -
                                      np.maximum(a[..., :2], b[..., :2])), axis=-1)
    return intersection / np.maximum(area(a) + area(b) - intersection, 1e-12)


def match(iou, threshold):
    pairs = np.argwhere(iou >= threshold)
    ordered = sorted(pairs.tolist(), key=lambda pair: (-iou[tuple(pair)], *pair))
    used_pred, used_gt, result = set(), set(), []
    for p, g in ordered:
        if p not in used_pred and g not in used_gt:
            used_pred.add(p)
            used_gt.add(g)
            result.append((p, g))
    return result


def records(samples, predictions):
    result = []
    for sample in samples:
        pred = np.asarray(predictions[sample.id], dtype=float).reshape(-1, 6)
        gt = corners(sample.boxes)
        iou = overlaps(pred, gt)
        compatible = np.where(pred[:, None, 0] == gt[None, :, 0], iou, 0)
        hits = np.zeros((len(pred), 10), dtype=bool)
        for k, level in enumerate(np.linspace(.5, .95, 10)):
            for p, g in match(compatible, level):
                hits[p, k] = True
        result.append((sample, pred, gt, iou, hits))
    return result


def metrics(data, names, thresholds, iou_level=.5, plot_dir=None):
    if not data:
        raise ValueError("Empty evaluation corpus")
    predictions = np.concatenate([r[1] for r in data])
    targets = np.concatenate([r[2] for r in data])
    hits = np.concatenate([r[4] for r in data])
    ap = {}
    if len(predictions) and len(targets):
        extra = dict(plot=True, save_dir=plot_dir, names=dict(enumerate(names))) if plot_dir else {}
        _, _, _, _, _, values, classes, *_ = ap_per_class(hits, predictions[:, 5],
                                                        predictions[:, 0], targets[:, 0], **extra)
        ap = dict(zip(classes, values))
    support = np.bincount(targets[:, 0].astype(int), minlength=len(names))
    tp, fp, fn = np.zeros((3, len(names)), dtype=int)
    matched_iou = []
    for sample, pred, gt, iou, _ in data:
        selected = np.flatnonzero(pred[:, 5] >= np.asarray(thresholds)[pred[:, 0].astype(int)])
        active = pred[selected, 0].astype(int)
        fp += np.bincount(active, minlength=len(names))
        fn += np.bincount(gt[:, 0].astype(int), minlength=len(names))
        pairs = match(np.where(active[:, None] == gt[None, :, 0], iou[selected], 0), iou_level)
        for p, g in pairs:
            cls = active[p]
            tp[cls] += 1
            fp[cls] -= 1
            fn[cls] -= 1
            matched_iou.append(iou[selected[p], g])
    present = support > 0
    table = pd.DataFrame(dict(cls=names, support=support, tp=tp, fp=fp, fn=fn,
                              precision=np.where(present, tp/np.maximum(1, tp+fp), np.nan),
                              recall=np.where(present, tp/np.maximum(1, support), np.nan),
                              f1=np.where(present, 2*tp/np.maximum(1, 2*tp+fp+fn), np.nan),
                              ap50=[ap.get(c, np.zeros(10))[0] if n else np.nan for c, n in enumerate(support)],
                              ap5095=[ap.get(c, np.zeros(10)).mean() if n else np.nan for c, n in enumerate(support)]))
    summary = table[["precision", "recall", "f1", "ap50", "ap5095"]].mean().to_dict()
    summary["mean_iou"] = float(np.mean(matched_iou)) if matched_iou else None
    return summary, table


def bootstrap(data, names, thresholds, iterations, seed, iou_level=.5):
    groups = defaultdict(list)
    for record in data:
        groups[record[0].group].append(record)
    buckets = []
    for group in groups.values():
        counts = np.zeros((2, len(names)), dtype=int)
        for _, pred, gt, iou, _ in group:
            ids = np.flatnonzero(pred[:, 5] >= np.asarray(thresholds)[pred[:, 0].astype(int)])
            active = pred[ids, 0]
            counts[1] += np.bincount(gt[:, 0].astype(int), minlength=len(names))
            for p, _ in match(np.where(active[:, None] == gt[None, :, 0], iou[ids], 0), iou_level):
                counts[0, int(active[p])] += 1
        buckets.append((np.concatenate([r[1] for r in group]),
                        np.concatenate([r[2][:, 0] for r in group]),
                        np.concatenate([r[4] for r in group]), counts))
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(iterations):
        selected = [buckets[i] for i in rng.integers(len(buckets), size=len(buckets))]
        p, gt, hits, counts = zip(*selected)
        p, gt, hits = np.concatenate(p), np.concatenate(gt), np.concatenate(hits)
        true, support = np.sum(counts, axis=0)
        valid = support > 0
        ap50 = ap5095 = np.nan
        if valid.any():
            ap50 = ap5095 = 0.
            if len(p):
                ap = ap_per_class(hits, p[:, 5], p[:, 0], gt)[5]
                ap50, ap5095 = ap[:, 0].mean(), ap.mean()
        recall = (true[valid]/support[valid]).mean() if valid.any() else np.nan
        estimates.append((ap50, ap5095, recall))
    return pd.DataFrame(estimates, columns=["ap50", "ap5095", "recall"]).quantile([.025, .975])
