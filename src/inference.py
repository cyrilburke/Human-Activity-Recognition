"""Shared checkpoint loading and prediction for scripts and future demo clients."""
import numpy as np
import torch

from src.dataset import CHANNEL_NAMES, CHANNEL_UNITS, CLASS_NAMES, validate_inputs
from src.model import build_model


def choose_device(requested="auto"):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but no CUDA GPU is available")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested, but MPS is not available")
    return device


def load_model(checkpoint_path, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("task") != "har_classification" or checkpoint.get("format_version") != 1:
        raise ValueError("Expected a HAR classification checkpoint (format version 1)")
    for key, expected in (("class_names", CLASS_NAMES), ("channel_names", CHANNEL_NAMES),
                          ("channel_units", CHANNEL_UNITS)):
        if tuple(checkpoint.get(key, ())) != expected:
            raise ValueError(f"Checkpoint {key} does not match the HAR data contract")
    config = dict(checkpoint["model_config"])
    model = build_model(config.pop("type"), **config)
    # Normalization and majority class are registered buffers in the state dict.
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint


def predict_probabilities(model, windows, batch_size=64, device=None):
    """Accept unnormalized SI-unit windows and return six softmax scores per row."""
    windows = validate_inputs(windows)
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    device = device if device is not None else next(model.buffers()).device
    model.eval()
    batches = []
    with torch.inference_mode():
        for start in range(0, len(windows), batch_size):
            batch = windows[start:start + batch_size]
            x = torch.from_numpy(batch.copy() if not batch.flags.writeable else batch).to(device)
            batches.append(model(x).softmax(dim=1).cpu().numpy())
    return np.concatenate(batches)


def predict_soft_average(models, windows, batch_size=64, device=None):
    """Run each specialist on the same windows and average class probabilities."""
    if not models:
        raise ValueError("predict_soft_average needs at least one model")
    total = None
    for model in models:
        scores = predict_probabilities(model, windows, batch_size=batch_size, device=device)
        if total is None:
            total = scores.copy()
        else:
            total += scores
    return total / len(models)
