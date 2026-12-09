"""UCI HAR windows in notebook channel order, with SI acceleration units."""
from pathlib import Path
from contextlib import contextmanager
from contextvars import ContextVar
from collections import OrderedDict
import copy

import numpy as np
import torch
from torch.utils.data import Dataset

CHANNEL_NAMES = tuple(f"{sensor}_{axis}" for sensor in
                      ("total_acc", "body_acc", "body_gyro") for axis in "xyz")
CLASS_NAMES = ("Walking", "Walking upstairs", "Walking downstairs",
               "Sitting", "Standing", "Lying down")
CHANNEL_UNITS = ("m/s^2",) * 6 + ("rad/s",) * 3
WINDOW_SIZE = 128
NUM_CHANNELS = len(CHANNEL_NAMES)
NUM_CLASSES = len(CLASS_NAMES)


def validate_inputs(X):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 3 or X.shape[1:] != (WINDOW_SIZE, NUM_CHANNELS) or len(X) == 0:
        raise ValueError("X must have nonempty shape (examples, 128, 9)")
    if not np.isfinite(X).all():
        raise ValueError("X contains non-finite values")
    return X


class HARDataset(Dataset):
    """Prepared NPZ: X=(N,128,9), integer y=(N,) in 0..5, subjects=(N,)."""

    def __init__(self, path: str | Path, require_targets: bool = True, transform=None):
        with np.load(path, allow_pickle=False) as data:
            if "X" not in data:
                raise ValueError(f"{path} does not contain X")
            self.X = validate_inputs(data["X"])
            self.y = data["y"].copy() if "y" in data else None
            self.subjects = data["subjects"].copy() if "subjects" in data else None
            for key, expected in (("channel_names", CHANNEL_NAMES),
                                  ("class_names", CLASS_NAMES), ("channel_units", CHANNEL_UNITS)):
                if key in data and tuple(data[key].tolist()) != expected:
                    raise ValueError(f"{key} does not match the HAR data contract")
        if require_targets and self.y is None:
            raise ValueError(f"Targets y are required but missing from {path}")
        if self.y is not None:
            if (self.y.shape != (len(self.X),) or self.y.dtype.kind not in "iu"
                    or np.any((self.y < 0) | (self.y >= NUM_CLASSES))):
                raise ValueError("y must be an integer vector with class indices 0..5")
            self.y = self.y.astype(np.int64)
        if self.subjects is not None:
            if (self.subjects.shape != (len(self.X),) or self.subjects.dtype.kind not in "iu"
                    or np.any(self.subjects <= 0)):
                raise ValueError("subjects must be a positive integer vector aligned with X")
        self.require_targets = require_targets
        self.transform = transform
        self._statistics = {}

    def __len__(self):
        return len(self.X)

    def __getitem__(self, index):
        window = self.X[index]
        x = torch.from_numpy(window.copy() if not window.flags.writeable else window)
        if self.transform is not None:
            # from_numpy shares storage; transforms must never edit the source arrays.
            x = self.transform(x.clone())
        return (x, torch.tensor(self.y[index], dtype=torch.long)) if self.require_targets else x

    def raw_statistics(self):
        if not self._statistics:
            self._statistics["mean"] = self.X.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
            self._statistics["std"] = self.X.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
        return self._statistics["mean"].copy(), self._statistics["std"].copy()

    def input_statistics(self):
        mean, std = self.raw_statistics()
        return mean.tolist(), np.where(std < 1e-6, 1.0, std).tolist()


_DATA_CACHE = ContextVar("har_data_cache", default=None)


@contextmanager
def reuse_datasets():
    """Bound a sequential sweep's cache to two immutable datasets; release on exit."""
    token = _DATA_CACHE.set(OrderedDict())
    try:
        yield
    finally:
        _DATA_CACHE.reset(token)


def load_dataset(path, factory=HARDataset):
    cache = _DATA_CACHE.get()
    if cache is None:
        return factory(path)
    path = Path(path).resolve()
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns)
    if key not in cache:
        while len(cache) >= 2:
            cache.popitem(last=False)
        dataset = factory(path)
        for array in (dataset.X, dataset.y, dataset.subjects):
            if array is not None:
                array.setflags(write=False)
        cache[key] = dataset
    cache.move_to_end(key)
    # A transform belongs to a trial, never the shared source arrays.
    return copy.copy(cache[key])


def load_uci_split(data_dir, split):
    """Load inertial files; convert g to m/s^2 like the EDA notebooks."""
    root = Path(data_dir) / split
    channels = [np.loadtxt(root / "Inertial Signals" / f"{name}_{split}.txt",
                           dtype=np.float32, ndmin=2) for name in CHANNEL_NAMES]
    X = np.stack(channels, axis=-1)
    X[:, :, :6] *= 9.80665
    X = validate_inputs(X)
    labels = np.loadtxt(root / f"y_{split}.txt", ndmin=1)
    subjects = np.loadtxt(root / f"subject_{split}.txt", ndmin=1)
    if (labels.shape != (len(X),) or not np.isin(labels, np.arange(1, 7)).all()
            or subjects.shape != (len(X),) or not np.isfinite(subjects).all()
            or np.any(subjects <= 0) or np.any(subjects != np.floor(subjects))):
        raise ValueError(f"Invalid or misaligned labels/subjects in {root}")
    return X, labels.astype(np.int64) - 1, subjects.astype(np.int64)
