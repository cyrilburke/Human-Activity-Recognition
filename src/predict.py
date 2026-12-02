"""Generate activity IDs, names, and probabilities from a trained HAR checkpoint."""
import argparse
from pathlib import Path

import numpy as np

from src.dataset import CLASS_NAMES, HARDataset
from src.inference import choose_device, load_model, predict_probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/processed/test.npz")
    parser.add_argument("--output", default="outputs/test_predictions.npz")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args()
    device = choose_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    dataset = HARDataset(args.input, require_targets=False)
    probabilities = predict_probabilities(model, dataset.X, args.batch_size, device)
    predictions = probabilities.argmax(axis=1)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(predictions=predictions, activity_ids=predictions + 1,
                   activity_names=np.asarray(CLASS_NAMES)[predictions],
                   probabilities=probabilities, class_names=CLASS_NAMES,
                   model=np.asarray(checkpoint["model_config"]["type"]))
    if dataset.subjects is not None:
        payload["subjects"] = dataset.subjects
    np.savez_compressed(output, **payload)
    print(f"Saved {len(predictions)} activity predictions to {output}")


if __name__ == "__main__":
    main()
