"""Evaluate specialist ensembles from YAML (soft average + optional deep blends)."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier

from src.dataset import CLASS_NAMES, HARDataset
from src.evaluate import classification_metrics
from src.inference import choose_device, load_model, predict_probabilities


def soft_average(probs_list, weights=None):
    stacked = np.stack(probs_list, axis=0)
    if weights is None:
        return stacked.mean(axis=0)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    return np.tensordot(w, stacked, axes=(0, 0))


def best_blend_weight(pa, pb, y, grid=None):
    grid = np.linspace(0.0, 1.0, 21) if grid is None else grid
    best_f1, best_w = -1.0, 0.5
    for w in grid:
        pred = soft_average([pa, pb], weights=[w, 1.0 - w]).argmax(1)
        f1 = float(f1_score(y, pred, average="macro", zero_division=0))
        if f1 > best_f1:
            best_f1, best_w = f1, float(w)
    return best_w, best_f1


def subject_folds(y, subjects, seed=444):
    if subjects is None or np.asarray(subjects).shape != np.asarray(y).shape:
        raise ValueError("Stacking requires aligned subject IDs")
    count = min(5, len(np.unique(subjects)))
    if count < 2:
        raise ValueError("Stacking requires at least two validation subjects")
    splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(y)), y, groups=subjects))


def stack_cv_f1(pa, pb, y, kind="logit", seed=444, *, subjects=None):
    feats = np.concatenate([pa, pb], axis=1)
    preds = np.zeros(len(y), dtype=int)
    for tr, te in subject_folds(y, subjects, seed):
        if kind == "logit":
            clf = LogisticRegression(max_iter=2000, solver="lbfgs", C=1.0)
        else:
            clf = MLPClassifier(
                hidden_layer_sizes=(32,),
                activation="relu",
                max_iter=400,
                random_state=seed,
                early_stopping=False,
            )
        clf.fit(feats[tr], y[tr])
        preds[te] = clf.predict(feats[te])
    return float(f1_score(y, preds, average="macro", zero_division=0)), preds


def pearson_hard_error(pa, pb, y):
    ea = (pa.argmax(1) != y).astype(np.float64)
    eb = (pb.argmax(1) != y).astype(np.float64)
    if ea.std() < 1e-12 or eb.std() < 1e-12:
        return None
    return float(np.corrcoef(ea, eb)[0, 1])


def run_ensemble(config):
    ensemble = config["ensemble"]
    members = ensemble["members"]
    if len(members) != 2:
        raise ValueError("Path 2 ensemble configs expect exactly two members")

    device = choose_device(config.get("device", "auto"))
    val = HARDataset(config["data"]["validation_file"])
    y = np.asarray(val.y)
    X = val.X

    probs = []
    member_metrics = {}
    for member in members:
        model, _ = load_model(member["checkpoint"], device=device)
        p = predict_probabilities(model, X, device=device)
        probs.append(p)
        pred = p.argmax(1)
        member_metrics[member["name"]] = {
            "checkpoint": member["checkpoint"],
            **classification_metrics(y, pred),
        }

    pa, pb = probs
    rho = pearson_hard_error(pa, pb, y)
    soft = soft_average([pa, pb])
    soft_pred = soft.argmax(1)
    soft_metrics = classification_metrics(y, soft_pred)

    w_a, weighted_f1 = best_blend_weight(pa, pb, y)
    weighted = soft_average([pa, pb], weights=[w_a, 1.0 - w_a])
    weighted_metrics = classification_metrics(y, weighted.argmax(1))

    seed = int(config.get("seed", 444))
    stack_f1, stack_pred = stack_cv_f1(pa, pb, y, kind="logit", seed=seed, subjects=val.subjects)
    mlp_f1, mlp_pred = stack_cv_f1(pa, pb, y, kind="mlp", seed=seed, subjects=val.subjects)

    names = [m["name"] for m in members]
    best_member = max(member_metrics[n]["macro_f1"] for n in names)
    primary = soft_metrics["macro_f1"]

    result = {
        "task": "har_ensemble",
        "format_version": 1,
        "run_name": config.get("run_name"),
        "pair": " and ".join(names),
        "members": names,
        "rho_hard": None if rho is None else round(rho, 4),
        "best_member_macro_f1": best_member,
        "member_metrics": member_metrics,
        "soft_average": {
            **soft_metrics,
            "lift_vs_best_member": primary - best_member,
        },
        "weighted_average": {
            **weighted_metrics,
            "weight_first_member": w_a,
            "note": "blend weight grid fit on full validation (optimistic)",
            "lift_vs_best_member": weighted_f1 - best_member,
        },
        "stack_logit_cv": {
            "macro_f1": stack_f1,
            "lift_vs_best_member": stack_f1 - best_member,
            "note": "Up to 5 subject-disjoint folds on validation concatenated probabilities",
            "classification_report": classification_metrics(y, stack_pred)[
                "classification_report"
            ],
        },
        "stack_mlp_cv": {
            "macro_f1": mlp_f1,
            "lift_vs_best_member": mlp_f1 - best_member,
            "note": "Up to 5 subject-disjoint folds on validation; multilayer perceptron (32)",
            "classification_report": classification_metrics(y, mlp_pred)[
                "classification_report"
            ],
        },
        "primary_method": "soft_average",
        "stack_cv_protocol": "subject_grouped_v1",
        "best_validation": soft_metrics,
        "class_names": list(CLASS_NAMES),
        "compose": ensemble.get("compose"),
    }
    if ensemble.get("compose") and "macro_f1" in ensemble["compose"]:
        result["soft_vs_compose"] = primary - float(ensemble["compose"]["macro_f1"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Ensemble YAML config")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    output_dir = Path(config["output_dir"])
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing output_dir: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    result = run_ensemble(config)
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    (output_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False)
    )

    soft = result["soft_average"]["macro_f1"]
    stack = result["stack_logit_cv"]["macro_f1"]
    print(
        f"{result['pair']}: soft average {soft:.4f} · "
        f"stack logit cross-validation {stack:.4f} · "
        f"rho {result['rho_hard']} · wrote {output_dir / 'metrics.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
