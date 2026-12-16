import json
from pathlib import Path
import random
import gc
from time import perf_counter, sleep

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.utils.torch_utils import strip_optimizer

from .augmentation import AUGMENTATION_KEYS
from .dataset import digest, save_json
from .output import relative_training_output
from .preprocessing import key_for


def initialize(seed, device, threads):
    random.seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark = False
    ultralytics.settings.update({"sync": False, "wandb": False, "mlflow": False, "tensorboard": False})
    return (0 if torch.cuda.is_available() else "cpu") if device == "auto" else device


def wait_for_resources(execution, device):
    deadline = perf_counter() + execution["resource_wait_seconds"]
    scale = 1024**3
    gc.collect()
    if device != "cpu":
        torch.cuda.empty_cache()
    while True:
        memory = Path("/proc/meminfo")
        available = next((int(line.split()[1])*1024 for line in memory.read_text().splitlines()
                          if line.startswith("MemAvailable:")), float("inf")) if memory.exists() else float("inf")
        free = torch.cuda.mem_get_info(int(device))[0] if device != "cpu" and str(device).isdigit() else (
            torch.cuda.mem_get_info()[0] if device != "cpu" else float("inf"))
        if available >= execution["min_available_ram_gib"]*scale and free >= execution["min_free_vram_gib"]*scale:
            return free/scale
        if perf_counter() >= deadline:
            raise RuntimeError("Not enough free memory to start training")
        print("Waiting for free memory", flush=True)
        sleep(15)


def train(identifier, experiment, data, epochs, config, experiments, device, overrides=None, final=False, callback=None):
    args = experiments["training"] | {k: 0 for k in AUGMENTATION_KEYS}
    if experiment.get("augment"):
        args.update(experiments["augmentation"])
    args["augmentations"] = []
    if "batch" in experiment:
        args["batch"] = experiment["batch"]
    args.update(overrides or {})
    args.update(imgsz=experiment.get("imgsz", args["imgsz"]), epochs=epochs, seed=config["seed"],
                device=device, amp=args["amp"] and device != "cpu",
                val=not final, patience=0 if final else args["patience"],
                data=str(data), plots=True, exist_ok=True)
    weights = Path("models") / experiment["model"]
    weights.parent.mkdir(exist_ok=True)
    model = YOLO(str(weights))
    key = key_for([args, experiment, digest(weights), ultralytics.__version__])
    project = Path("artifacts/experiments").resolve()
    name = f"{identifier}-{key}"
    folder = project / name
    marker = folder / "complete.json"
    last = folder / "weights" / "last.pt"
    best = folder / "weights" / ("deploy.pt" if final else "best.pt")
    if marker.is_file() and last.is_file() and config["execution"]["reuse_checkpoints"]:
        if final and not best.is_file():
            with relative_training_output(ultralytics.utils.LOGGER):
                strip_optimizer(last, str(best))
        if best.is_file():
            result = json.loads(marker.read_text())
            for name in ("seconds", "process_peak_rss_mb", "peak_reserved_vram_mb", "vram_mb"):
                result.pop(name, None)
            if final and result["checkpoint"] != str(best.relative_to(Path.cwd())):
                result.update(checkpoint=str(best.relative_to(Path.cwd())), model_mb=best.stat().st_size/1e6)
                save_json(marker, result)
            return result
    resume = last.is_file() and not marker.exists() and config["execution"]["resume_interrupted"]
    free_vram = wait_for_resources(config["execution"], device)
    if not resume and device != "cpu":
        scaling = max(1, (args["imgsz"]/640)**2) * (1.5 if experiment["model"] == "yolo11s.pt" else 1)
        if free_vram < 10:
            args["batch"] = min(args["batch"], max(2, int(2 * free_vram / scaling)))
    while True:
        try:
            if resume:
                model = YOLO(str(last))
            if callback:
                model.add_callback("on_fit_epoch_end", callback)
            if final:
                def skip_validation(trainer):
                    trainer.validate = lambda: (dict(trainer.metrics), 0.0)
                    trainer.final_eval = lambda: None
                model.add_callback("on_train_start", skip_validation)
            with relative_training_output(ultralytics.utils.LOGGER):
                model.train(**args, project=str(project), name=name, resume=str(last) if resume else False)
            break
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or args["batch"] <= 1 or device == "cpu" or resume:
                raise
            args["batch"] //= 2
            model = YOLO(str(weights))
            torch.cuda.empty_cache()
    if final:
        with relative_training_output(ultralytics.utils.LOGGER):
            strip_optimizer(last, str(best))
    result = dict(id=identifier, status="complete", checkpoint=str(best.relative_to(Path.cwd())),
                  folder=str(folder.relative_to(Path.cwd())),
                  batch=int(model.trainer.batch_size), model_mb=best.stat().st_size/1e6)
    save_json(marker, result)
    return result
