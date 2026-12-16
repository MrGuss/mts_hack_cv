from itertools import combinations

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .dataset import corners


def quality(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return dict(sharpness=cv2.Laplacian(gray, cv2.CV_64F).var(), brightness=gray.mean(),
                contrast=gray.std(), saturation=cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1].mean(),
                overexposed=(gray >= 250).mean(), underexposed=(gray <= 5).mean())


def summarize(samples, names, tag, metrics, figures):
    rows, boxes, close = [], [], []
    cooccur = np.zeros((len(names), len(names)), dtype=int)
    for s in samples:
        rows.append(dict(id=s.id, status=s.status, boxes=len(s.boxes), **quality(cv2.imread(str(s.image)))))
        present = sorted({b[0] for b in s.boxes})
        cooccur[np.ix_(present, present)] += 1
        for c, x, y, w, h in s.boxes:
            boxes.append(dict(id=s.id, cls=names[c], x=x, y=y, width=w, height=h, area=w*h, ratio=w/h))
        for a, b in combinations(corners(s.boxes), 2):
            if a[0] != b[0] or np.array_equal(a, b):
                continue
            intersection = np.prod(np.maximum(0, np.minimum(a[3:], b[3:])-np.maximum(a[1:3], b[1:3])))
            union = np.prod(a[3:]-a[1:3])+np.prod(b[3:]-b[1:3])-intersection
            if union and intersection/union >= .95:
                close.append(dict(id=s.id, cls=names[int(a[0])], iou=intersection/union,
                                  first=a[1:].tolist(), second=b[1:].tolist()))
    images = pd.DataFrame(rows)
    annotations = pd.DataFrame(boxes)
    counts = annotations["cls"].value_counts()
    summary = pd.DataFrame(dict(images=np.diag(cooccur), boxes=counts.reindex(names, fill_value=0)), index=names)
    for name, table in {"images": images, "boxes": annotations, "classes": summary,
                        "cooccurrence": pd.DataFrame(cooccur, index=names, columns=names),
                        "near_annotations": pd.DataFrame(close, columns=["id", "cls", "iou", "first", "second"])}.items():
        table.to_csv(metrics / f"{tag}_{name}.csv", index=name in {"classes", "cooccurrence"}, index_label="class")
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    summary.plot.barh(ax=axes[0, 0])
    axes[0, 1].hist(images["boxes"], bins=25)
    axes[0, 1].set_title("Разметок на изображение")
    axes[0, 2].imshow(cooccur, cmap="Blues")
    axes[0, 2].set(xticks=range(len(names)), yticks=range(len(names)), yticklabels=names)
    axes[0, 2].set_xticklabels(names, rotation=60, ha="right")
    for cls, group in annotations.groupby("cls"):
        axes[1, 0].scatter(group.x, group.y, s=4, alpha=.35, label=cls)
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_title("Центры bounding boxes")
    axes[1, 1].hist(images[["brightness", "contrast", "saturation"]].values, label=["brightness", "contrast", "saturation"])
    axes[1, 1].legend()
    axes[1, 2].hist(np.log1p(images.sharpness))
    axes[1, 2].set_title("log(1 + variance of Laplacian)")
    fig.savefig(figures / f"{tag}_overview.png")
    plt.show()
    geometry, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    for ax, col in zip(axes.flat, ("width", "height", "area", "ratio")):
        annotations.boxplot(column=col, by="cls", ax=ax, rot=70, grid=False)
        ax.set_yscale("log")
    geometry.suptitle("Размеры bounding boxes по классам")
    geometry.savefig(figures / f"{tag}_geometry.png")
    plt.show()
    return summary, images
