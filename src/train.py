"""Train HAR models from YAML; select checkpoints using validation macro F1."""
import argparse
import copy
import csv
from contextlib import contextmanager
import itertools
import json
from pathlib import Path
import random
import re
import shutil
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from src.augmentation import build_augmentation, resolve_augmentation
from src.dataset import CHANNEL_NAMES, CHANNEL_UNITS, CLASS_NAMES, HARDataset, load_dataset, reuse_datasets
from src.evaluate import evaluate
from src.inference import choose_device
from src.model import build_model


def flatten_dict(values, parent_key="", sep="."):
    result = {}
    for key, value in values.items():
        name = f"{parent_key}{sep}{key}" if parent_key else key
        if isinstance(value, dict):
            result.update(flatten_dict(value, name, sep))
        else:
            result[name] = value
    return result


def next_grid_folder(base_output_dir):
    number = 1
    while Path(f"{base_output_dir}_{number}").exists():
        number += 1
    return Path(f"{base_output_dir}_{number}")


def expand_grid(config):
    config = copy.deepcopy(config)
    grid = config.pop("grid_search")
    if not isinstance(grid, dict) or not grid or any(
            not isinstance(values, list) or not values for values in grid.values()):
        raise ValueError("grid_search must contain nonempty value lists")
    grid_dir = next_grid_folder(config.get("output_dir", f"outputs/{config['model']['type']}"))
    model_keys = {"hidden_channels", "num_layers", "kernel_size", "dropout"}
    allowed = {"learning_rate", "weight_decay", "batch_size", "epochs", "patience",
               "seed", "num_threads", "num_workers",
               "augmentation.rotation.enabled", "augmentation.rotation.probability",
               "augmentation.rotation.angle_jitter_degrees",
               "augmentation.noise.enabled", "augmentation.noise.probability",
               "augmentation.noise.std_ratio",
               "augmentation.jitter.enabled", "augmentation.jitter.probability",
               "augmentation.jitter.std",
               "augmentation.scale.enabled", "augmentation.scale.probability",
               "augmentation.scale.min_scale", "augmentation.scale.max_scale",
               "augmentation.magnitude_warp.enabled", "augmentation.magnitude_warp.probability",
               "augmentation.magnitude_warp.sigma", "augmentation.magnitude_warp.knots",
               "augmentation.time_warp.enabled", "augmentation.time_warp.probability",
               "augmentation.time_warp.sigma", "augmentation.time_warp.knots",
               "augmentation.time_mask.enabled", "augmentation.time_mask.probability",
               "augmentation.time_mask.max_width", "augmentation.time_mask.num_masks",
               } | {f"model.{key}" for key in model_keys}
    paths = []
    for name in grid:
        canonical = f"model.{name}" if name in model_keys else name
        if canonical not in allowed:
            raise ValueError(f"Unsupported grid_search parameter: {name}")
        if canonical in paths:
            raise ValueError(f"Repeated grid_search parameter: {canonical}")
        paths.append(canonical)
    trials = []
    for number, values in enumerate(itertools.product(*grid.values()), start=1):
        trial = copy.deepcopy(config)
        for name, value in zip(paths, values):
            parts = name.split(".")
            target = trial
            for part in parts[:-1]:
                target = target.setdefault(part, {})
            target[parts[-1]] = value
        trial["output_dir"] = str(grid_dir / f"trial_{number:02d}")
        trials.append((f"{grid_dir.name}/trial{number}", trial))
    return trials


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def load_config(path):
    with open(path, encoding="utf-8") as stream:
        return yaml.safe_load(stream)


@contextmanager
def tracking_run(config, run_name, params):
    """Yield a W&B run when enabled (otherwise None); always finish it."""
    settings = config.get("wandb") or {}
    if not settings.get("enabled", False):
        yield None
        return
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "W&B is enabled but not installed. Install requirements.txt with your "
            "training Python environment, or set wandb.enabled: false."
        ) from exc
    run = wandb.init(project=settings.get("project", "human-activity-recognition"),
                     entity=settings.get("entity"), mode=settings.get("mode"),
                     group=settings.get("group"), name=run_name, config=params)
    try:
        yield run
    except BaseException:
        run.finish(exit_code=1)
        raise
    run.finish()


def log_outputs(run, run_name, output_dir):
    import wandb
    # Artifact names allow only letters, digits, dashes, underscores, and dots.
    artifact = wandb.Artifact(re.sub(r"[^\w.-]", "-", run_name), type="model")
    for name in ("best_model.pt", "history.json", "metrics.json", "resolved_config.yaml"):
        artifact.add_file(str(output_dir / name))
    run.log_artifact(artifact)


def validate_partitions(training, validation):
    if training.subjects is None or validation.subjects is None:
        raise ValueError("Training and validation require subjects; run src.prepare_data first")
    if np.intersect1d(training.subjects, validation.subjects).size:
        raise ValueError("Training and validation subjects overlap")
    for name, dataset in (("training", training), ("validation", validation)):
        if len(np.unique(dataset.y)) != len(CLASS_NAMES):
            raise ValueError(f"All six activities must be present in {name}")


def run_training(config, run_name=None):
    seed = int(config.get("seed", 444))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if "num_threads" in config:
        torch.set_num_threads(int(config["num_threads"]))
    model_cfg = copy.deepcopy(config["model"])
    model_type = model_cfg["type"]
    augmentation = resolve_augmentation(config.get("augmentation"))
    if model_type == "majority" and any(item["enabled"] for item in augmentation.values()):
        raise ValueError("Augmentation applies to trainable models, not the majority baseline")
    batch_size = int(config.get("batch_size", 64))
    epochs = int(config.get("epochs", 20))
    patience = int(config.get("patience", 5))
    if batch_size < 1 or epochs < 1 or patience < 0:
        raise ValueError("batch_size/epochs must be positive; patience must be nonnegative")
    device = choose_device(config.get("device", "auto"))
    training = load_dataset(config["data"]["train_file"], factory=HARDataset)
    validation = load_dataset(config["data"]["validation_file"], factory=HARDataset)
    validate_partitions(training, validation)
    mean, std = training.input_statistics()
    training.transform = build_augmentation(augmentation, training.raw_statistics()[1])
    model_options = {key: value for key, value in model_cfg.items() if key != "type"}
    if model_type == "majority":
        model_options["majority_class"] = int(np.bincount(training.y, minlength=6).argmax())
        model_cfg["majority_class"] = model_options["majority_class"]
    model = build_model(model_type, input_mean=mean, input_std=std, **model_options).to(device)
    training_loader = DataLoader(training, batch_size=batch_size, shuffle=True,
        num_workers=int(config.get("num_workers", 0)), generator=torch.Generator().manual_seed(seed))
    validation_loader = DataLoader(validation, batch_size=batch_size)
    output_dir = Path(config.get("output_dir", f"outputs/{model_type}"))
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_model.pt"
    resolved_config = copy.deepcopy(config)
    resolved_config["model"] = model_cfg
    resolved_config["augmentation"] = augmentation
    (output_dir / "resolved_config.yaml").write_text(yaml.safe_dump(resolved_config, sort_keys=False), encoding="utf-8")

    # Local files are always saved and remain authoritative; W&B tracking is optional.
    run_name = run_name or config.get("run_name", model_type)
    optimizer = None if model_type == "majority" else torch.optim.Adam(
        model.parameters(), lr=float(config.get("learning_rate", 1e-3)),
        weight_decay=float(config.get("weight_decay", 0.0)))
    history = []
    best_key = (-float("inf"), -float("inf"))
    best_metrics = None
    best_epoch = 0
    stale_epochs = 0
    started = time.perf_counter()
    params = {**flatten_dict(resolved_config), "runtime_device": str(device)}
    with tracking_run(config, run_name, params) as run:
        for epoch in range(1, (1 if optimizer is None else epochs) + 1):
            if optimizer is not None:
                model.train()
                total_loss, correct, count = 0.0, 0, 0
                for x, y in training_loader:
                    x, y = x.to(device), y.to(device)
                    optimizer.zero_grad()
                    logits = model(x)
                    loss = torch.nn.functional.cross_entropy(logits, y)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite training loss")
                    loss.backward()
                    optimizer.step()
                    total_loss += loss.item() * len(y)
                    correct += (logits.argmax(dim=1) == y).sum().item()
                    count += len(y)
                train_metrics = {"training_loss": total_loss / count, "training_accuracy": correct / count}
            else:
                baseline_metrics = evaluate(model, training_loader, device)
                train_metrics = {"training_loss": baseline_metrics["loss"], "training_accuracy": baseline_metrics["accuracy"]}
            validation_metrics = evaluate(model, validation_loader, device)
            if not np.isfinite(validation_metrics["loss"]):
                raise RuntimeError("Non-finite validation loss")
            row = {"epoch": epoch, **train_metrics,
                   **{f"validation_{key}": validation_metrics[key] for key in ("loss", "accuracy", "macro_f1")}}
            history.append(row)
            if run:
                run.log({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
            print(f"Epoch {epoch:02d}: loss {train_metrics['training_loss']:.4f}; "
                  f"validation accuracy {validation_metrics['accuracy']:.4f}; "
                  f"macro F1 {validation_metrics['macro_f1']:.4f}", flush=True)
            key = (validation_metrics["macro_f1"], -validation_metrics["loss"])
            if key > best_key:
                best_key, best_epoch, best_metrics = key, epoch, validation_metrics
                stale_epochs = 0
                torch.save({"task": "har_classification", "format_version": 1,
                    "model_config": model_cfg, "model_state_dict": model.state_dict(),
                    "augmentation": augmentation,
                    "channel_names": list(CHANNEL_NAMES), "channel_units": list(CHANNEL_UNITS),
                    "class_names": list(CLASS_NAMES), "input_mean": mean, "input_std": std,
                    "window_size": 128, "sampling_rate_hz": 50, "seed": seed,
                    "training_subjects": np.unique(training.subjects).tolist(),
                    "validation_subjects": np.unique(validation.subjects).tolist(),
                    "best_epoch": best_epoch, "validation_metrics": best_metrics}, checkpoint_path)
            else:
                stale_epochs += 1
            if patience and stale_epochs >= patience:
                print(f"Early stopping after {epoch} epochs.")
                break
        metrics = {"model": model_type, "device": str(device), "epochs_completed": len(history),
                   "augmentation": augmentation,
                   "best_epoch": best_epoch, "best_validation": best_metrics,
                   "training_seconds": time.perf_counter() - started,
                   "parameter_count": sum(p.numel() for p in model.parameters()),
                   "checkpoint": str(checkpoint_path)}
        write_json(output_dir / "history.json", history)
        write_json(output_dir / "metrics.json", metrics)
        if run:
            run.summary["best_validation_macro_f1"] = best_metrics["macro_f1"]
            run.summary["best_epoch"] = best_epoch
            if (config.get("wandb") or {}).get("log_artifacts", True):
                log_outputs(run, run_name, output_dir)
    print(f"Saved {model_type} results to {output_dir}")
    return metrics


def run_grid_search(config, *, dry_run=False):
    """Train independent trials and retain a ranked, incrementally saved summary."""
    if config["model"]["type"] == "majority":
        raise ValueError("grid_search does not apply to the majority baseline")
    trials = expand_grid(config)
    grid_dir = Path(trials[0][1]["output_dir"]).parent
    print(f"Grid search: {len(trials)} trials; output: {grid_dir}", flush=True)
    for parameter, values in config["grid_search"].items():
        print(f"  {parameter}: {values}")
    if dry_run:
        print("Preview only: no training or files written.")
        return {"trial_count": len(trials), "output_dir": str(grid_dir)}

    # Do not reuse a prior sweep's folder, even if another process claimed it.
    grid_dir.mkdir(parents=True, exist_ok=False)
    (grid_dir / "grid_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    rows = []
    best_key = (-float("inf"), -float("inf"))
    best_trial = None
    fields = ["rank", "trial", "validation_macro_f1", "validation_accuracy", "validation_loss",
              "best_epoch", "epochs_completed", "training_seconds", "parameter_count",
              "checkpoint", *[f"param.{key}" for key in config["grid_search"]]]

    def save_summary(status, error=None):
        ranked = sorted(rows, key=lambda row: (-row["validation_macro_f1"], row["validation_loss"]))
        ranked = [dict(row, rank=index) for index, row in enumerate(ranked, start=1)]
        summary = {"status": status, "planned_trials": len(trials), "completed_trials": len(rows),
                   "selection_metric": "validation_macro_f1 (higher), then validation_loss (lower)",
                   "best_trial": best_trial,
                   "best_checkpoint": str(grid_dir / "best_model.pt") if best_trial else None,
                   "trials": ranked}
        if error is not None:
            summary["error"] = error
        write_json(grid_dir / "grid_results.json", summary)
        with (grid_dir / "leaderboard.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(ranked)
        return summary

    save_summary("running")
    try:
        with reuse_datasets():
            for index, (name, trial) in enumerate(trials, start=1):
                print(f"\nTrial {index}/{len(trials)}: {name}", flush=True)
                metrics = run_training(trial, name)
                validation = metrics["best_validation"]
                if not all(np.isfinite(validation[key]) for key in ("macro_f1", "accuracy", "loss")):
                    raise ValueError(f"Non-finite validation metrics in {name}")
                row = {"trial": name, "validation_macro_f1": validation["macro_f1"],
                       "validation_accuracy": validation["accuracy"], "validation_loss": validation["loss"],
                       **{key: metrics[key] for key in ("best_epoch", "epochs_completed", "training_seconds",
                                                       "parameter_count", "checkpoint")}}
                flat = flatten_dict(trial)
                for parameter in config["grid_search"]:
                    key = parameter if parameter in flat else f"model.{parameter}"
                    row[f"param.{parameter}"] = flat[key]
                key = (validation["macro_f1"], -validation["loss"])
                if key > best_key:
                    temporary = grid_dir / "best_model.pt.tmp"
                    shutil.copyfile(metrics["checkpoint"], temporary)
                    temporary.replace(grid_dir / "best_model.pt")
                    resolved_path = Path(trial["output_dir"]) / "resolved_config.yaml"
                    best_config = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
                    # Re-running the exported config should not overwrite the winning trial.
                    best_config["output_dir"] = str(grid_dir / "retrain")
                    (grid_dir / "best_config.yaml").write_text(
                        yaml.safe_dump(best_config, sort_keys=False), encoding="utf-8")
                    best_key, best_trial = key, name
                rows.append(row)
                save_summary("running")
                print(f"Completed {index}/{len(trials)} | validation macro F1 {key[0]:.4f} | "
                      f"best so far: {best_trial} ({best_key[0]:.4f})", flush=True)
    except KeyboardInterrupt:
        save_summary("interrupted", "Stopped by user; completed trials are retained.")
        raise
    except Exception as exc:
        save_summary("failed", f"{type(exc).__name__}: {exc}")
        raise
    summary = save_summary("complete")
    print(f"\nWinner: {best_trial} | validation macro F1 {best_key[0]:.4f}")
    print(f"Ranked results: {grid_dir / 'leaderboard.csv'}")
    print("Restart the live server to use this sweep's winner:")
    checkpoint = grid_dir / "best_model.pt"
    print(f'Windows: .\\.venv\\Scripts\\python.exe -m src.sensor_logger_live --checkpoint "{checkpoint}" --port 8000')
    print(f'macOS / Linux: .venv/bin/python -m src.sensor_logger_live --checkpoint "{checkpoint}" --port 8000')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/lstm/path1/baseline/lstm.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Preview a grid without training or writing files")
    args = parser.parse_args()
    config = load_config(args.config)
    if "grid_search" not in config:
        if args.dry_run:
            parser.error("--dry-run requires a config containing grid_search")
        run_training(config)
    else:
        run_grid_search(config, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
