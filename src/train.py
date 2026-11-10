"""Train or evaluate one model from a YAML configuration."""
import argparse
import copy
import itertools
import json
import os
import random
from pathlib import Path
import mlflow
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from src.dataset import SSTDataset
from src.evaluate import rmse
from src.model import build_model


def flatten_dict(d, parent_key="", sep="."):
    items = {}

    for key, value in d.items():
        new_key = f"{parent_key}{sep}{key}" if parent_key else key

        if isinstance(value, dict):
            items.update(flatten_dict(value, new_key, sep))
        else:
            items[new_key] = value

    return items


def next_grid_folder(base_output_dir):
    """Return the first unused folder: outputs/small_cnn_grid_1, _2, _3, ..."""
    number = 1
    while Path(f"{base_output_dir}_{number}").exists():
        number += 1
    return Path(f"{base_output_dir}_{number}")


def expand_grid(config):
    """Return (run_name, config) for every combination in the grid_search section."""
    grid = config.pop("grid_search")
    names = list(grid.keys())
    # Each grid search launch gets its own numbered folder, e.g. outputs/small_cnn_grid_2
    grid_dir = next_grid_folder(config.get(
        "output_dir", f"outputs/{config['model']['type']}"))
    trials = []
    # itertools.product gives every combination of the value lists
    for number, values in enumerate(itertools.product(*grid.values()), start=1):
        # fresh copy so trials never share settings
        trial_config = copy.deepcopy(config)
        for name, value in zip(names, values):
            if name == "hidden_channels":
                trial_config["model"]["hidden_channels"] = value
            else:
                trial_config[name] = value
        trial_config["output_dir"] = str(
            grid_dir / f"trial_{number:02d}")  # own folder per trial
        # MLflow name, e.g. small_cnn_grid_2/trial7
        run_name = f"{grid_dir.name}/trial{number}"
        trials.append((run_name, trial_config))
    return trials


def choose_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA GPU is available")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested, but MPS is not available")
    return torch.device(requested)


def evaluate(model, loader, mask, device):
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            predictions.append(model(x.to(device)).cpu())
            targets.append(y)
    return float(rmse(torch.cat(predictions), torch.cat(targets), mask))


def run_training(config, run_name):
    seed = int(config.get("seed", 444))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model_cfg = config["model"]
    model_type = model_cfg["type"]
    batch_size = int(config.get("batch_size", 64))
    device = choose_device(config.get("device", "auto"))
    validation = SSTDataset(config["data"]["validation_file"])
    validation_loader = DataLoader(
        validation, batch_size=batch_size, shuffle=False)
    mask = torch.from_numpy(validation.mask)
    output_dir = Path(config.get("output_dir", f"outputs/{model_type}"))
    output_dir.mkdir(parents=True, exist_ok=True)

    if model_type == "persistence":
        model = build_model("persistence").to(device)
        score = evaluate(model, validation_loader, mask, device)
        metrics = {"model": model_type, "validation_mean_rmse_c": score}
    else:
        training = SSTDataset(config["data"]["train_file"])
        if not np.array_equal(training.mask, validation.mask):
            raise ValueError("Training and validation masks do not match")
        mean, std = training.input_statistics()
        model_options = {}
        if model_type == "transformer":
            model_options = {
                "nhead": int(model_cfg.get("nhead", 4)),
                "num_layers": int(model_cfg.get("num_layers", 2)),
                "dim_feedforward": int(model_cfg.get("dim_feedforward", 128)),
                "dropout": float(model_cfg.get("dropout", 0.1)),
            }
        model = build_model(model_type, hidden_channels=int(model_cfg.get(
            "hidden_channels", 32)), input_mean=mean, input_std=std, **model_options).to(device)
        training_loader = DataLoader(
            training, batch_size=batch_size, shuffle=True, num_workers=int(config.get("num_workers", 0)))
        optimizer = torch.optim.Adam(model.parameters(), lr=float(config.get(
            "learning_rate", 1e-3)), weight_decay=float(config.get("weight_decay", 0.0)))
        epochs = int(config.get("epochs", 10))
        history = []
        best_score = float("inf")
        checkpoint_path = output_dir / "best_model.pt"
        best_epoch = None
        with mlflow.start_run(run_name=run_name):
            mlflow.log_params(flatten_dict(config))
            mlflow.log_param("runtime_device", str(device))
            for epoch in range(1, epochs + 1):
                model.train()
                total_squared_error = 0.0
                total_values = 0
                mask_device = mask.to(device)
                for x, y in training_loader:
                    x, y = x.to(device), y.to(device)
                    optimizer.zero_grad()
                    prediction = model(x)
                    error = (prediction[:, :, mask_device] -
                             y[:, :, mask_device]) ** 2
                    loss = error.mean()
                    loss.backward()
                    optimizer.step()
                    total_squared_error += float(error.detach().sum().cpu())
                    total_values += error.numel()
                train_rmse = (total_squared_error / total_values) ** 0.5
                validation_score = evaluate(
                    model, validation_loader, mask, device)
                mlflow.log_metrics({
                    "training_rmse_c": train_rmse,
                    "validation_mean_rmse_c": validation_score,
                }, step=epoch)
                history.append({"epoch": epoch, "training_rmse_c": train_rmse,
                               "validation_mean_rmse_c": validation_score})
                print(
                    f"Epoch {epoch:02d}: training RMSE {train_rmse:.4f} C; validation mean RMSE {validation_score:.4f} C")
                if validation_score < best_score:
                    best_score = validation_score
                    best_epoch = epoch
                    torch.save({"model_type": model_type, "model_config": model_cfg, "input_mean": mean, "input_std": std,
                               "model_state_dict": model.state_dict(), "validation_mean_rmse_c": best_score}, checkpoint_path)
            history_path = output_dir / "history.json"
            history_path.write_text(json.dumps(
                history, indent=2) + "\n", encoding="utf-8")
            score = best_score
            metrics = {"model": model_type, "device": str(device), "epochs": epochs, "input_mean_c": mean,
                       "input_std_c": std, "best_validation_mean_rmse_c": score, "checkpoint": str(checkpoint_path)}
            metrics_path = output_dir / "metrics.json"
            metrics_path.write_text(json.dumps(
                metrics, indent=2) + "\n", encoding="utf-8")
            mlflow.log_metric("best_validation_mean_rmse_c", best_score)
            mlflow.log_param("best_epoch", best_epoch)
            mlflow.log_artifact(str(checkpoint_path),
                                artifact_path="checkpoints")
            mlflow.log_artifact(str(history_path), artifact_path="results")
            mlflow.log_artifact(str(metrics_path), artifact_path="results")
            config_path = output_dir / "resolved_config.yaml"
            config_path.write_text(yaml.safe_dump(
                config, sort_keys=False), encoding="utf-8")
            mlflow.log_artifact(str(config_path), artifact_path="results")

    print(f"Validation mean RMSE: {score:.4f} C")
    print(f"Saved results to {output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.yaml")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    mlflow.set_tracking_uri(os.environ.get(
        "MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    mlflow.set_experiment("ocean-forecasting-competition")
    model_type = config["model"]["type"]

    if "grid_search" not in config:          # ordinary config: one run, same as before
        run_training(config, run_name=model_type)
        return
    if model_type == "persistence":
        raise ValueError(
            "grid_search does not apply to the persistence baseline")

    trials = expand_grid(config)
    print(f"Grid search: {len(trials)} trials")
    for number, (trial_name, trial_config) in enumerate(trials, start=1):
        print(f"\n=== Trial {number}/{len(trials)}: {trial_name} ===")
        # each trial = its own MLflow run
        run_training(trial_config, run_name=trial_name)

    print(
        f"\nAll trials completed. Check the MLflow UI at {mlflow.get_tracking_uri()}.")


if __name__ == "__main__":
    main()