import math

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from .dataset import corners


def gallery(samples, names, path, predictions=None, titles=None, columns=4):
    if not samples:
        return
    fig, axes = plt.subplots(math.ceil(len(samples)/columns), columns, squeeze=False,
                             figsize=(4*columns, 4*math.ceil(len(samples)/columns)), constrained_layout=True)
    for ax in axes.flat:
        ax.axis("off")
    for index, (ax, sample) in enumerate(zip(axes.flat, samples)):
        image = cv2.cvtColor(cv2.imread(str(sample.image)), cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        ax.imshow(image)
        ax.set_title(titles[index] if titles else sample.image.stem[:33], fontsize=9)
        predicted = predictions.get(sample.id, []) if predictions is not None else []
        if isinstance(predicted, dict):
            layers = (("lime", predicted["tp_gt"], "TP GT"), ("red", predicted["fn"], "FN"),
                      ("cyan", predicted["tp_pred"], "TP"), ("orange", predicted["fp"], "FP"))
        else:
            layers = (("lime", corners(sample.boxes), "GT"), ("orange", predicted, "pred"))
        for color, detections, label in layers:
            for cls, x1, y1, x2, y2, *score in detections:
                ax.add_patch(Rectangle((x1*w, y1*h), (x2-x1)*w, (y2-y1)*h, fill=False, color=color, linewidth=1))
                text = f"{label} {names[int(cls)]}" + (f" {score[0]:.2f}" if score else "")
                ax.text(x1*w, y1*h, text, fontsize=6, color=color, backgroundcolor="black", clip_on=True)
    fig.savefig(path, dpi=120)
    plt.show()


def plot_quality(diagnostics, path):
    features = {
        "sharpness": "Резкость",
        "brightness": "Яркость",
        "contrast": "Контраст",
        "overexposed": "Доля светлых пикселей",
        "underexposed": "Доля тёмных пикселей",
    }
    fig, axes = plt.subplots(2, len(features), figsize=(17, 7), sharey=True, layout="constrained")
    fig.suptitle("Качество детекции в зависимости от свойств изображения")
    for col, (feature, label) in enumerate(features.items()):
        group = diagnostics.loc[diagnostics.feature == feature].sort_values("bin")
        positions = range(1, len(group) + 1)
        for row, (metric, color) in enumerate((("recall", "tab:blue"), ("precision", "tab:orange"))):
            ax = axes[row, col]
            ax.set_title(label)
            ax.plot(positions, group[metric], "o-", color=color)
            ax.set_xticks(list(positions), [f"{i}\n(n={n})" for i, n in zip(positions, group.images)])
            ax.set_xlabel("Группа по возрастанию признака")
            ax.set_ylabel("Recall (полнота)" if metric == "recall" else "Precision (точность)")
            ax.set_ylim(0, 1)
            ax.grid(axis="y", alpha=.25)
            if group.empty:
                ax.text(.5, .5, "Группы отсутствуют", transform=ax.transAxes, ha="center")
    fig.savefig(path, dpi=120)
    plt.show()
    plt.close(fig)
