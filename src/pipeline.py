"""Orchestration for the notebook's data and experiment stages."""
from collections import Counter
import fcntl
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .augmentation import BackgroundReplacer, background_pool, perturb
from .calibration import fit, reliability
from .dataset import digest, save_json
from .evaluation import bootstrap, match, metrics, records
from .inference import Detector
from .eda import quality
from .preprocessing import cached_transform, key_for, materialize
from .tiling import tiles
from .training import train, wait_for_resources
from .tuning import tune
from .visualization import gallery


class Pipeline:
    def __init__(self, config, experiments, device):
        self.cfg, self.exp, self.device = config, experiments, device
        self.names = config["classes"]["names"]
        self.seed = config["seed"]
        self.eval = config["evaluation"]
        self.default = [self.eval["default_threshold"]] * len(self.names)
        self.dirs = {k: Path("artifacts") / k for k in ("metrics", "manifests", "figures", "experiments")}
        for path in self.dirs.values():
            path.mkdir(parents=True, exist_ok=True)
        self.cache = config["data"]["cache_path"]
        lock = Path(self.cache) / "notebook.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        self._run_lock = lock.open("a")
        try:
            fcntl.flock(self._run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._run_lock.close()
            raise RuntimeError("The pipeline is already running in this workspace") from None
        self.reuse = config["execution"]["reuse_cache"]
        self.pools = background_pool(config["data"]["backgrounds_path"], self.seed)
        self.background = None
        self.results = {}

    def partition(self, fold):
        return ([s for s in self.dev if self.folds[s.group] != fold],
                [s for s in self.dev if self.folds[s.group] == fold])

    def set_split(self, dev, test, folds):
        self.dev, self.test, self.folds = dev, test, folds
        rows = []
        for name, samples in [("test", test), ("development", dev)] + [
                (f"fold_{f}_{part}", samples) for f in sorted(set(folds.values()))
                for part, samples in zip(("train", "val"), self.partition(f))]:
            counts = Counter(box[0] for s in samples for box in s.boxes)
            rows.append(dict(split=name, images=len(samples), groups=len({s.group for s in samples}),
                             negatives=sum(s.status == "negative" for s in samples),
                             **{cls: counts.get(i, "N/A") for i, cls in enumerate(self.names)}))
        table = pd.DataFrame(rows)
        table.to_csv(self.dirs["metrics"] / "split_support.csv", index=False)
        for fold in sorted(set(folds.values())):
            self.data(self.partition(fold), {}, f"fold-{fold}")
        materialize(self.cfg["data"]["processed_path"], {"train": dev, "val": dev, "test": test}, self.names)
        return table

    def transform(self, samples, namespace, kind):
        output = []
        for sample in samples:
            seed = (self.seed + int(sample.id[:8], 16)) % (2**32)
            if kind == "background":
                pool = self.pools[namespace.split("/")[-1]]
                if pool:
                    if self.background is None:
                        wait_for_resources(self.cfg["execution"], self.device)
                        self.background = BackgroundReplacer(self.cfg, self.device)
                    output.extend(self.background.composite(sample, pool, namespace, seed))
                continue
            if kind == "tiles":
                params = self.cfg["tiling"] | {"layout": "fixed_stride_pad"}
                fn = lambda image, boxes, _: tiles(image, boxes, params["size"], params["overlap"])
            else:
                params = self.cfg["robustness"]
                fn = lambda image, boxes, state: perturb(image, boxes, state, kind, params)
            output.extend(cached_transform(sample, self.cache, f"{namespace}/{kind}", params, seed, fn, self.reuse))
        if kind == "background" and self.background is not None:
            self.background.model = None
        return output

    def data(self, partition, spec, namespace):
        training, validation = partition
        if spec.get("backgrounds"):
            training = training + self.transform(training, f"{namespace}/train", "background")
        if spec.get("tiled"):
            training = self.transform(training, f"{namespace}/train", "tiles")
        return materialize(self.cfg["data"]["processed_path"], {"train": training, "val": validation}, self.names)

    def evaluate(self, run, spec, samples, label, thresholds=None, device=None, intervals=False):
        folder = self.dirs["metrics"] / label
        folder.mkdir(parents=True, exist_ok=True)
        hardware = self.device if device is None else device
        path = folder / "predictions.json"
        marker = folder / "prediction_key.json"
        key = key_for([digest(Path(run["checkpoint"])), spec, hardware, self.cfg["tiling"],
                       self.eval["raw_confidence"], self.eval["nms_iou"],
                       [(sample.id, sample.digest) for sample in samples]])
        if self.reuse and path.exists() and marker.exists() and json.loads(marker.read_text()) == key:
            prediction = json.loads(path.read_text())
        else:
            detector = Detector(run["checkpoint"], hardware, spec, self.cfg, refine_tiles=False)
            prediction = detector.corpus(samples)
            save_json(path, prediction)
            save_json(marker, key)
        data = records(samples, prediction)
        cutoff = self.default if thresholds is None else thresholds
        summary, table = metrics(data, self.names, cutoff, self.eval["iou_threshold"], folder)
        table.to_csv(folder / "classes.csv", index=False, na_rep="N/A")
        save_json(folder / "summary.json", summary)
        if intervals:
            bootstrap(data, self.names, cutoff, self.eval["bootstrap_iterations"], self.seed,
                      self.eval["iou_threshold"]).to_csv(folder / "bootstrap.csv", index_label="quantile")
        return summary, data

    def run(self, identifier, spec, fold, epochs, overrides=None, callback=None, prepared=None):
        partition = self.partition(fold)
        data = prepared or self.data(partition, spec, f"fold-{fold}")
        result = train(identifier, spec, data, epochs, self.cfg, self.exp, self.device, overrides, callback=callback)
        summary, _ = self.evaluate(result, spec, partition[1], f"{identifier}_validation")
        result.update(summary)
        self.results[identifier] = result
        self.table()
        return result

    def table(self):
        table = pd.DataFrame(self.results.values())
        table.to_csv(self.dirs["metrics"] / "experiments.csv", index=False)
        return table

    def baseline(self):
        spec = self.exp["matrix"]["E01"]
        self.run("E01", spec, 0, self.exp["training"]["epochs"])
        return self.table()

    def screen(self):
        epochs = self.exp["schedule"]["screening_epochs"]
        for identifier, spec in self.exp["matrix"].items():
            if identifier in self.results:
                continue
            if spec.get("backgrounds") and not self.pools["train"]:
                reason = "Local background pool is empty"
            else:
                if spec.get("backgrounds"):
                    training, validation = self.partition(0)
                    generated = self.transform(training, "fold-0/train", "background")
                    if not generated:
                        self.results[identifier] = dict(id=identifier, status="skipped", reason="No accepted SAM composites")
                        continue
                    prepared = self.data((training+generated, validation), {}, "fold-0")
                else:
                    prepared = None
                self.run(identifier, spec, 0, epochs, prepared=prepared)
                continue
            self.results[identifier] = dict(id=identifier, status="skipped", reason=reason)
        return self.table()

    def select(self):
        completed = [identifier for identifier in self.exp["matrix"]
                     if self.results[identifier]["status"] == "complete"]
        if not completed:
            return None
        def rank(identifier):
            result = self.results[identifier]
            table = pd.read_csv(self.dirs["metrics"] / f"{identifier}_validation/classes.csv")
            recall = table.loc[table.cls != "foreign_object", "recall"].mean()
            sample = self.partition(0)[1][:8]
            detector = Detector(result["checkpoint"], self.device, self.exp["matrix"][identifier], self.cfg,
                                refine_tiles=False)
            latency = detector.median_latency_ms(sample)
            return result["recall"], recall, result["ap5095"], -latency, -result["model_mb"]
        return max(completed, key=rank)

    def optimize(self, selected):
        if selected is None:
            return {}
        spec = self.exp["matrix"][selected]
        schedule = self.exp["schedule"]
        data = self.data(self.partition(0), spec, "fold-0")
        best, trials = tune(spec, data, schedule["trials"], schedule["trial_epochs"], self.seed,
                            lambda i, s, d, e, p, c: self.run(i, s, 0, e, p, c, d))
        by_number = {trial.number: trial for trial in trials}
        for number in range(schedule["trials"]):
            identifier = f"E{7+number:02d}"
            trial = by_number.get(number)
            if identifier not in self.results:
                self.results[identifier] = (dict(id=identifier, status=trial.state.name.lower(), ap5095=trial.value,
                                                 recall=trial.user_attrs.get("recall")) if trial else
                                            dict(id=identifier, status="skipped", reason="Trial did not run"))
        self.table()
        return best

    def cross_validate(self, selected, overrides):
        if selected is None:
            return [], []
        spec = self.exp["matrix"][selected]
        epochs = self.exp["training"]["epochs"]
        oof, best_epochs, summaries = [], [], []
        for fold in sorted(set(self.folds.values())):
            identifier = f"E{11+fold:02d}"
            result = self.run(identifier, spec, fold, epochs, overrides)
            summaries.append({key: result[key] for key in ("ap50", "ap5095", "recall", "precision", "f1")})
            cached = self.dirs["metrics"] / f"{identifier}_validation" / "predictions.json"
            predictions = json.loads(cached.read_text())
            oof.extend(records(self.partition(fold)[1], predictions))
            logs = pd.read_csv(Path(result["folder"]) / "results.csv")
            logs.columns = logs.columns.str.strip()
            if logs["metrics/mAP50-95(B)"].notna().any():
                best_epochs.append(int(logs.loc[logs["metrics/mAP50-95(B)"].idxmax(), "epoch"]))
        if summaries:
            pd.DataFrame(summaries).agg(["mean", "std"]).to_csv(self.dirs["metrics"] / "cv_summary.csv", index_label="statistic")
        self.table()
        return oof, best_epochs

    def final(self, selected, overrides, best_epochs):
        if selected is None:
            return None
        spec = self.exp["matrix"][selected]
        epochs = max(1, round(float(np.median(best_epochs)))) if best_epochs else self.exp["schedule"]["screening_epochs"]
        data = self.data((self.dev, self.dev), spec, "final")
        result = train("E14", spec, data, epochs, self.cfg, self.exp, self.device, overrides, final=True)
        self.results["E14"] = result
        save_json(self.dirs["manifests"] / "final.json", dict(selected=selected, spec=spec, overrides=overrides,
                                                            epochs=epochs, checkpoint=result["checkpoint"]))
        self.table()
        return result

    def calibrate(self, oof, selected):
        if not oof and selected:
            spec = self.exp["matrix"][selected]
            _, oof = self.evaluate(self.results[selected], spec, self.partition(0)[1], "calibration_validation")
        if not oof:
            return self.default, None, []
        thresholds, model, obs = fit(oof, self.names, self.eval)
        levels = [{"class": name, "threshold": t} for name, t in zip(self.names, thresholds)]
        pd.DataFrame(levels).to_csv(self.dirs["metrics"] / "thresholds.csv", index=False)
        save_json(self.dirs["manifests"] / "confidence.json", dict(thresholds=thresholds,
                  platt=None if model is None else {"coef": model.coef_.tolist(), "intercept": model.intercept_.tolist()}))
        fig, ax = plt.subplots(figsize=(7, 5))
        stats = []
        ax.plot([0, 1], [0, 1], color="black", linestyle="--")
        for c, name in enumerate(self.names):
            bins, values = reliability(obs[obs.cls == c])
            ax.plot(bins.confidence, bins.accuracy, "o-", label=name)
            stats.append({"class": name, **values})
        ax.set(xlabel="Confidence", ylabel="Доля корректных детекций")
        ax.legend()
        fig.savefig(self.dirs["figures"] / "reliability.png")
        plt.show()
        pd.DataFrame(stats).to_csv(self.dirs["metrics"] / "calibration.csv", index=False)
        pd.DataFrame({name: metrics(oof, self.names, cutoff, self.eval["iou_threshold"])[0]
                      for name, cutoff in [("default", self.default), ("class_thresholds", thresholds)]}).to_csv(
                          self.dirs["metrics"] / "threshold_comparison.csv", index_label="metric")
        return thresholds, model, oof

    def robustness(self, selected, final, thresholds):
        if final is None:
            return pd.DataFrame()
        spec = self.exp["matrix"][selected]
        rows = []
        for profile in ("clean", "lighting", "perspective", "background", "degradation", "combined"):
            altered = self.test if profile == "clean" else self.transform(self.test, "robustness/test", profile)
            if not altered:
                rows.append(dict(model="E14", profile=profile, status="no accepted images"))
                continue
            sources = {}
            if profile != "clean":
                for sample in altered:
                    sources[sample.id] = json.loads((sample.image.parent/"manifest.json").read_text())["source"]
            source_ids = set(sources.values())
            clean = self.test if profile == "clean" else [s for s in self.test if s.id in source_ids]
            summary, _ = self.evaluate(final, spec, altered, f"E14_{profile}", thresholds)
            reference = summary if profile == "clean" else self.evaluate(
                final, spec, clean, f"E14_{profile}_control", thresholds)[0]
            delta = {key: reference[key]-summary[key] for key in ("ap50", "ap5095", "recall", "precision", "f1")}
            relative = {f"{key}_relative_drop": value/reference[key] if reference[key] else None for key, value in delta.items()}
            rows.append(dict(model="E14", profile=profile, n=len(altered), status="complete", **summary,
                             **{f"{key}_drop": value for key, value in delta.items()}, **relative))
        table = pd.DataFrame(rows)
        table.to_csv(self.dirs["metrics"] / "robustness.csv", index=False)
        if "recall_drop" in table:
            drops = table.set_index("profile")[["recall_drop", "ap50_drop", "precision_drop"]]
            drops.columns = ["Recall", "AP50", "Precision"]
            ax = drops.plot.bar(xlabel="Профиль искажения", ylabel="Падение метрики", rot=25)
            ax.axhline(0, color="gray", linewidth=0.8)
            ax.figure.tight_layout()
            ax.figure.savefig(self.dirs["figures"] / "robustness.png")
            plt.show()
        return table

    def error_gallery(self, data, thresholds):
        floor = self.cfg["execution"]["error_analysis_confidence_floor"]
        thresholds = np.maximum(thresholds, floor)
        labels, ranked = {}, []
        sharpness = {r[0].id: quality(cv2.imread(str(r[0].image)))["sharpness"] for r in data}
        low_sharpness = np.quantile(list(sharpness.values()), .2)
        matrix = np.zeros((len(self.names)+1, len(self.names)+1), dtype=int)
        for sample, pred, gt, iou, _ in data:
            active = np.flatnonzero(pred[:, 5] >= thresholds[pred[:, 0].astype(int)])
            p = pred[active]
            overlap = iou[active]
            level = self.eval["iou_threshold"]
            pairs = match(np.where(p[:, None, 0] == gt[None, :, 0], overlap, 0), level)
            pi, gi = [a for a, _ in pairs], [b for _, b in pairs]
            fp = [i for i in range(len(p)) if i not in pi]
            fn = [i for i in range(len(gt)) if i not in gi]
            labels[sample.id] = dict(tp_gt=gt[gi], tp_pred=p[pi], fp=p[fp], fn=gt[fn])
            for a, b in match(overlap, level):
                matrix[int(gt[b, 0]), int(p[a, 0])] += 1
            geometric = match(overlap, level)
            for a in set(range(len(p))) - {a for a, _ in geometric}:
                matrix[-1, int(p[a, 0])] += 1
            for b in set(range(len(gt))) - {b for _, b in geometric}:
                matrix[int(gt[b, 0]), -1] += 1
            notes, hypotheses = {}, {}
            if fp and fn and np.any(overlap[np.ix_(fp, fn)] >= level):
                notes["classification"] = "Перекрытие с GT и другой класс"
                hypotheses["classification"] = "Возможно визуальное сходство классов"
            if fp and fn and np.any((overlap[np.ix_(fp, fn)] > .1) & (overlap[np.ix_(fp, fn)] < level)):
                notes["localization"] = "Недостаточный IoU"
                hypotheses["localization"] = "Возможно модель выделила часть видимого дефекта"
            if any(np.prod(gt[b, 3:]-gt[b, 1:3]) < .0025 for b in fn):
                notes["small"] = "Пропуск малого дефекта"
                hypotheses["small"] = "Возможно мало пикселей для различения дефекта"
            if fp:
                notes["false_positive"] = "Детекция без совпадения"
                hypotheses["false_positive"] = "Возможно срабатывание на похожую текстуру"
            if fn:
                notes["miss"] = "Пропущенный дефект"
                hypotheses["miss"] = "Возможно детектору не хватило различимых признаков"
            if (fp or fn) and sharpness[sample.id] <= low_sharpness:
                notes["quality"] = "Резкость в нижнем квинтиле holdout"
                hypotheses["quality"] = "Возможно потеря мелких деталей при низкой резкости"
            ranked.append((sample, len(fp)+len(fn), notes, hypotheses))
        classes = self.names + ["background"]
        pd.DataFrame(matrix, index=classes, columns=classes).to_csv(self.dirs["metrics"] / "confusion.csv", index_label="true_class")
        fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
        ax.imshow(matrix)
        ax.set(yticks=range(len(classes)), yticklabels=classes, xticks=range(len(classes)),
               xticklabels=classes, xlabel="Предсказание", ylabel="Разметка")
        ax.tick_params(axis="x", labelrotation=60)
        fig.savefig(self.dirs["figures"] / "confusion.png")
        plt.show()
        candidates = sorted((r for r in ranked if r[1]), key=lambda r: (-len(r[2]), -r[1]))
        examples = []
        categories = ("small", "false_positive", "classification", "localization", "quality")
        for category in categories:
            candidate = next((r for r in candidates if category in r[2] and r[0].id not in {e[0][0].id for e in examples}), None)
            if candidate:
                examples.append((candidate, category))
        for candidate in candidates:
            if len(examples) >= 5:
                break
            if candidate[0].id not in {e[0][0].id for e in examples}:
                examples.append((candidate, next(iter(candidate[2]))))
        gallery([r[0] for r, _ in examples], self.names, self.dirs["figures"]/"errors.png",
                labels, [r[2][category] for r, category in examples])
        table = pd.DataFrame([dict(image=str(r[0].image), category=category, observation=r[2][category],
                                   hypothesis=r[3][category]) for r, category in examples])
        table.to_csv(self.dirs["metrics"]/"error_examples.csv", index=False)
        return table
