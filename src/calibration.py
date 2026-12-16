import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .evaluation import match


def observations(records, iou_level):
    rows = []
    for sample, pred, gt, iou, _ in records:
        correct = {p for p, _ in match(np.where(pred[:, None, 0] == gt[None, :, 0], iou, 0), iou_level)}
        rows.extend((sample.group, int(row[0]), row[5], p in correct) for p, row in enumerate(pred))
    return pd.DataFrame(rows, columns=["group", "cls", "confidence", "correct"])


def reliability(values):
    data = values.assign(bin=pd.cut(values.confidence, np.linspace(0, 1, 11), include_lowest=True))
    bins = data.groupby("bin", observed=True).agg(confidence=("confidence", "mean"),
                                                accuracy=("correct", "mean"), count=("correct", "size"))
    return bins, dict(ece=(abs(bins.confidence-bins.accuracy)*bins["count"]).sum()/max(1, len(data)),
                      brier=((data.confidence-data.correct.astype(float))**2).mean())


def fit(records, names, cfg):
    data = observations(records, cfg["iou_threshold"])
    support = np.bincount(np.concatenate([r[2][:, 0] for r in records]).astype(int), minlength=len(names))
    minimum = cfg["min_support"]

    def pick(values, total, beta, fallback):
        if total < minimum or values.correct.sum() < minimum:
            return fallback
        groups = values.groupby("confidence", sort=True).correct.agg(["sum", "size"]).iloc[::-1]
        tp = groups["sum"].cumsum()
        f = (1+beta**2)*tp/(beta**2*total+groups["size"].cumsum())
        return float(f.idxmax())

    overall = pick(data, support.sum(), 2, cfg["default_threshold"])
    thresholds = [pick(data[data.cls == c], support[c], 1 if name == "foreign_object" else 2, overall)
                  if cfg["per_class_thresholds"] else overall for c, name in enumerate(names)]
    model = None
    if cfg["calibrate_confidence"] and len(data) and data.correct.value_counts().reindex([True, False], fill_value=0).min() >= minimum:
        model = LogisticRegression().fit(data[["confidence"]], data.correct)
    return thresholds, model, data


def compare_quality(records, quality, cfg, seed):
    from sklearn.model_selection import GroupShuffleSplit

    data = observations(records, cfg["iou_threshold"])
    if data.group.nunique() < 5:
        return pd.DataFrame()
    # Associate each prediction with its own image using the same record order.
    ids = [sample.id for sample, pred, *_ in records for _ in pred]
    features = ["sharpness", "brightness", "contrast", "overexposed", "underexposed"]
    frame = quality.set_index("id").loc[ids, features].reset_index(drop=True)
    data = data.join(frame)
    train, validation = next(GroupShuffleSplit(n_splits=1, test_size=.3, random_state=seed).split(
        data, groups=data.group))
    sample, held_out = data.iloc[train], data.iloc[validation]
    minimum = cfg["min_support"]
    if min(sample.correct.value_counts().reindex([True, False], fill_value=0)) < minimum:
        return pd.DataFrame()
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    result = {"raw": reliability(held_out)[1]}
    for label, columns in [("platt", ["confidence"]), ("platt_quality", ["confidence", *features])]:
        model = make_pipeline(StandardScaler(), LogisticRegression()).fit(sample[columns], sample.correct)
        scored = held_out.assign(confidence=model.predict_proba(held_out[columns])[:, 1])
        result[label] = reliability(scored)[1]
    return pd.DataFrame(result)
