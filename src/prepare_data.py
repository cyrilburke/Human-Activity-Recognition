"""Create reproducible participant-disjoint HAR training/validation/test arrays."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from src.dataset import CHANNEL_NAMES, CHANNEL_UNITS, CLASS_NAMES, load_uci_split


def prepare_data(data_dir="data", output_dir="data/processed", seed=444, validation_fraction=0.2):
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    X, y, subjects = load_uci_split(data_dir, "train")
    test_X, test_y, test_subjects = load_uci_split(data_dir, "test")
    if np.intersect1d(subjects, test_subjects).size:
        raise ValueError("Official training and test subjects overlap")
    splitter = GroupShuffleSplit(n_splits=1, test_size=validation_fraction, random_state=seed)
    train_idx, val_idx = next(splitter.split(X, y, groups=subjects))
    partitions = {"train": (X[train_idx], y[train_idx], subjects[train_idx]),
                  "validation": (X[val_idx], y[val_idx], subjects[val_idx]),
                  "test": (test_X, test_y, test_subjects)}
    for name, (_, labels, _) in partitions.items():
        if len(np.unique(labels)) != len(CLASS_NAMES):
            raise ValueError(f"{name} does not include all six activities; choose another split")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metadata = {"seed": seed, "validation_fraction": validation_fraction,
                "channel_names": CHANNEL_NAMES, "channel_units": CHANNEL_UNITS,
                "class_names": CLASS_NAMES, "label_base": 0, "sampling_rate_hz": 50,
                "window_size": 128, "partitions": {}}
    for name, (windows, labels, people) in partitions.items():
        np.savez_compressed(output / f"{name}.npz", X=windows, y=labels, subjects=people,
                            channel_names=CHANNEL_NAMES, channel_units=CHANNEL_UNITS,
                            class_names=CLASS_NAMES)
        metadata["partitions"][name] = {"windows": len(windows),
            "subjects": np.unique(people).tolist(),
            "class_counts": np.bincount(labels, minlength=6).tolist()}
    (output / "split.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=444)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()
    print(json.dumps(prepare_data(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
