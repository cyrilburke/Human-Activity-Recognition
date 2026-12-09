"""Process-wide inference models; rooms retain only their own selection and state."""
from pathlib import Path
import threading

import yaml

from src.inference import load_model, predict_soft_average

DEFAULT_MODEL_CONFIG = "configs/live/models.yaml"


class LiveModelRegistry:
    def __init__(self, entries, default="lstm_soft"):
        if not entries or default not in entries:
            raise ValueError("The default live model must exist in the registry")
        self.entries = {}
        for name, entry in entries.items():
            models = tuple(entry["models"])
            if not models:
                raise ValueError(f"Live model {name} has no checkpoints")
            self.entries[name] = {"label": entry["label"], "models": models}
        self.default = default
        # Bound activation memory across rooms, not just within each room.
        self.inference_lock = threading.Lock()

    def available(self):
        return [{"id": name, "label": entry["label"], "available": True}
                for name, entry in self.entries.items()]

    def predict(self, name, windows):
        with self.inference_lock:
            return predict_soft_average(self.entries[name]["models"], windows)


def load_registry(config_path=DEFAULT_MODEL_CONFIG):
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    entries = {}
    loaded = {}
    for name, entry in config["models"].items():
        models = []
        for checkpoint in entry["checkpoints"]:
            path = Path(checkpoint).resolve()
            if path not in loaded:
                loaded[path], _ = load_model(path)
            models.append(loaded[path])
        entries[name] = {"label": entry["label"], "models": models}
    return LiveModelRegistry(entries, config.get("default", "lstm_soft"))
