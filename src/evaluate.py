"""Classification metrics and explicit held-out evaluation for HAR checkpoints."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from src.augmentation import rotate_yz_window
from src.dataset import CLASS_NAMES, HARDataset


def classification_metrics(targets, predictions):
    labels = list(range(len(CLASS_NAMES)))
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, labels=labels, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(targets, predictions, labels=labels).tolist(),
        "classification_report": classification_report(targets, predictions, labels=labels,
            target_names=CLASS_NAMES, output_dict=True, zero_division=0),
        "class_names": list(CLASS_NAMES),
    }


def evaluate(model, loader, device):
    model.eval()
    predictions, targets = [], []
    total_loss = 0.0
    with torch.inference_mode():
        for x, y in loader:
            logits = model(x.to(device))
            total_loss += torch.nn.functional.cross_entropy(logits, y.to(device), reduction="sum").item()
            predictions.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(y.numpy())
    if not targets:
        raise ValueError("Cannot evaluate an empty dataset")
    targets = np.concatenate(targets)
    metrics = classification_metrics(targets, np.concatenate(predictions))
    metrics["loss"] = total_loss / len(targets)
    return metrics


def main():
    from src.inference import choose_device, load_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--input", default="data/processed/test.npz")
    parser.add_argument("--output", help="JSON output path; defaults to outputs/test_metrics[_yzANGLE].json")
    parser.add_argument("--rotation-degrees", type=int, choices=[0, 90, 180, 270], default=0,
                        help="Explicit robustness check: rotate every input around x; default is clean evaluation")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args()
    device = choose_device(args.device)
    model, checkpoint = load_model(args.checkpoint, device)
    transform = (partial(rotate_yz_window, quarter_turns=args.rotation_degrees // 90)
                 if args.rotation_degrees else None)
    dataset = HARDataset(args.input, transform=transform)
    metrics = evaluate(model, DataLoader(dataset, batch_size=args.batch_size), device)
    metrics.update(model=checkpoint["model_config"]["type"], input=str(args.input),
                   checkpoint=str(args.checkpoint), examples=len(dataset),
                   input_rotation_degrees=args.rotation_degrees)
    suffix = f"_yz{args.rotation_degrees}" if args.rotation_degrees else ""
    output = Path(args.output or f"outputs/test_metrics{suffix}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Accuracy: {metrics['accuracy']:.4f}; macro F1: {metrics['macro_f1']:.4f}")
    print(f"Saved evaluation to {output}")


if __name__ == "__main__":
    main()
