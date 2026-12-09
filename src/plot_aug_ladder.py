"""Plot LSTM aug-ladder checks vs a clean baseline.

Three figures for each completed run folder under outputs/:
1. Beats A0: val macro-F1 bar (+ delta)
2. Does not wreck a class: per-class F1 vs baseline
3. Looks stable enough: val macro-F1 by epoch

Example:
  python -m src.plot_aug_ladder \\
    --baseline outputs/lstm \\
    --runs outputs/lstm_rotation \\
    --out outputs/damian-lstm/aug_ladder
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CLASS_KEYS = (
    "Walking",
    "Walking upstairs",
    "Walking downstairs",
    "Sitting",
    "Standing",
    "Lying down",
)


def load_run(path: Path):
    metrics = json.loads((path / "metrics.json").read_text(encoding="utf-8"))
    history = json.loads((path / "history.json").read_text(encoding="utf-8"))
    return metrics, history


def class_f1(metrics):
    report = metrics["best_validation"]["classification_report"]
    return [float(report[name]["f1-score"]) for name in CLASS_KEYS]


def run_label(path: Path) -> str:
    if path.name == "lstm":
        return "A0 clean"
    if path.name.startswith("lstm_"):
        return path.name[len("lstm_") :]
    return path.name


def plot_macro_f1(baseline_metrics, runs, out_dir: Path):
    labels = []
    values = []
    for path, metrics, _ in runs:
        labels.append(run_label(path))
        values.append(float(metrics["best_validation"]["macro_f1"]))
    baseline_f1 = float(baseline_metrics["best_validation"]["macro_f1"])
    deltas = [v - baseline_f1 for v in values]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["#4C78A8" if i == 0 else ("#59A14F" if d >= 0 else "#E15759")
              for i, d in enumerate(deltas)]
    bars = ax.bar(labels, values, color=colors)
    ax.axhline(baseline_f1, color="#333333", linestyle="--", linewidth=1, label="A0 macro-F1")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Validation macro-F1")
    ax.set_title("Beats A0? Validation macro-F1 by run")
    for bar, value, delta in zip(bars, values, deltas):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.01,
                f"{value:.3f}\n({delta:+.3f})", ha="center", va="bottom", fontsize=8)
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = out_dir / "01_beats_a0_macro_f1.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_class_f1(baseline_metrics, runs, out_dir: Path):
    baseline = class_f1(baseline_metrics)
    x = np.arange(len(CLASS_KEYS))
    width = min(0.8 / len(runs), 0.25)
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (path, metrics, _) in enumerate(runs):
        offset = (i - (len(runs) - 1) / 2) * width
        ax.bar(x + offset, class_f1(metrics), width=width, label=run_label(path))
    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_KEYS, rotation=25, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Validation F1")
    ax.set_title("Does not wreck a class? Per-class F1 vs baseline")
    ax.legend()
    fig.tight_layout()
    class_path = out_dir / "02_class_f1.png"
    fig.savefig(class_path, dpi=150)
    plt.close(fig)

    # Delta bars for non-baseline runs.
    others = [(p, m) for p, m, _ in runs if p.name != "lstm"]
    if others:
        fig, axes = plt.subplots(len(others), 1, figsize=(10, 2.8 * len(others)), squeeze=False)
        for ax, (run_path, metrics) in zip(axes[:, 0], others):
            delta = np.array(class_f1(metrics)) - np.array(baseline)
            colors = ["#59A14F" if d >= 0 else "#E15759" for d in delta]
            ax.bar(CLASS_KEYS, delta, color=colors)
            ax.axhline(0, color="#333333", linewidth=1)
            ax.set_ylabel("F1 delta vs A0")
            ax.set_title(f"Class F1 change: {run_label(run_path)}")
            ax.set_ylim(-0.2, 0.2)
            ax.tick_params(axis="x", rotation=25)
        fig.tight_layout()
        delta_path = out_dir / "02b_class_f1_delta.png"
        fig.savefig(delta_path, dpi=150)
        plt.close(fig)
        return class_path, delta_path
    return class_path, None


def plot_stability(runs, out_dir: Path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for path, metrics, history in runs:
        epochs = [row["epoch"] for row in history]
        f1 = [row["validation_macro_f1"] for row in history]
        line, = ax.plot(epochs, f1, marker="o", markersize=3, label=run_label(path))
        best_epoch = metrics["best_epoch"]
        best_f1 = metrics["best_validation"]["macro_f1"]
        ax.scatter([best_epoch], [best_f1], color=line.get_color(), s=60, zorder=5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation macro-F1")
    ax.set_title("Looks stable enough? Val macro-F1 over training (dot = best checkpoint)")
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    fig.tight_layout()
    path = out_dir / "03_stability_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="outputs/lstm")
    parser.add_argument("--runs", nargs="+", required=True,
                        help="Output folders to compare, including baseline if desired")
    parser.add_argument("--out", default="outputs/damian-lstm/aug_ladder")
    args = parser.parse_args()

    baseline = Path(args.baseline)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_metrics, baseline_history = load_run(baseline)
    runs = []
    seen = set()
    for raw in [str(baseline), *args.runs]:
        path = Path(raw)
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        metrics, history = load_run(path)
        runs.append((path, metrics, history))

    files = [
        plot_macro_f1(baseline_metrics, runs, out_dir),
        *plot_class_f1(baseline_metrics, runs, out_dir),
        plot_stability(runs, out_dir),
    ]
    print(f"Wrote figures to {out_dir}")
    for path in files:
        if path is not None:
            print(f"  {path}")


if __name__ == "__main__":
    main()
