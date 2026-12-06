"""Optuna for two-specialist ensembles (Path 2 stack / Path 3 soft+weighted).

Each trial trains both members with the sampled hparams (and seed), then scores
validation fusion metrics. Primary objective is selected with --objective:
  stack    → stack-logit 5-fold CV macro F1 (Path 2 default)
  soft     → equal soft-average macro F1
  weighted → best val-weighted soft-average macro F1 (grid-fit blend weight)
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from src.dataset import HARDataset
from src.ensemble_eval import best_blend_weight
from src.inference import choose_device, load_model, predict_probabilities
from src.train import load_config, next_grid_folder, run_training
from src.tune import (
    apply_params,
    best_trial,
    log_optuna_study_start,
    sample_params,
    search_space,
)

OBJECTIVE_KEYS = {
    "stack": "stack_logit_cv_macro_f1",
    "soft": "soft_average_macro_f1",
    "weighted": "weighted_average_macro_f1",
}


def stack_logit_cv_f1(pa, pb, y, seed=444):
    feats = np.concatenate([pa, pb], axis=1)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    preds = np.zeros(len(y), dtype=int)
    for tr, te in skf.split(feats, y):
        clf = LogisticRegression(max_iter=2000, solver="lbfgs", C=1.0)
        clf.fit(feats[tr], y[tr])
        preds[te] = clf.predict(feats[te])
    return float(f1_score(y, preds, average="macro", zero_division=0))


def soft_average_f1(pa, pb, y):
    pred = ((pa + pb) / 2.0).argmax(1)
    return float(f1_score(y, pred, average="macro", zero_division=0))


def validate_ensemble_config(config):
    ensemble = config.get("ensemble")
    if not isinstance(ensemble, dict):
        raise ValueError("Config must contain an ensemble section")
    members = ensemble.get("members")
    if not isinstance(members, list) or len(members) != 2:
        raise ValueError("ensemble.members must be a list of exactly two members")
    for member in members:
        if not member.get("name"):
            raise ValueError("Each ensemble member needs a name")
        if not isinstance(member.get("augmentation"), dict):
            raise ValueError(f"Member {member.get('name')} needs an augmentation block")
    data = config.get("data") or {}
    for key in ("train_file", "validation_file"):
        if not data.get(key):
            raise ValueError(f"Config must set data.{key}")
        if Path(data[key]).stem == "test":
            raise ValueError("The official test set must not be used for tuning")
    if (config.get("model") or {}).get("type") != "lstm":
        raise ValueError("Ensemble Optuna currently supports model.type=lstm only")


def member_train_config(base, member, trial_dir, seed, run_name):
    config = copy.deepcopy(base)
    config.pop("ensemble", None)
    config["augmentation"] = copy.deepcopy(member["augmentation"])
    config["output_dir"] = str(Path(trial_dir) / member["name"])
    config["seed"] = seed
    config["run_name"] = f"{run_name}/{member['name']}"
    if (config.get("wandb") or {}).get("enabled", False):
        config["wandb"].setdefault("group", Path(trial_dir).parent.name)
    return config


def evaluate_stack(member_dirs, validation_file, seed):
    device = choose_device("auto")
    val = HARDataset(validation_file)
    y = np.asarray(val.y)
    X = val.X
    probs = []
    member_f1 = {}
    for folder in member_dirs:
        model, _ = load_model(str(Path(folder) / "best_model.pt"), device=device)
        p = predict_probabilities(model, X, device=device)
        probs.append(p)
        member_f1[Path(folder).name] = float(
            f1_score(y, p.argmax(1), average="macro", zero_division=0)
        )
    stack_f1 = stack_logit_cv_f1(probs[0], probs[1], y, seed=seed)
    soft_f1 = soft_average_f1(probs[0], probs[1], y)
    blend_w, weighted_f1 = best_blend_weight(probs[0], probs[1], y)
    return {
        "stack_logit_cv_macro_f1": stack_f1,
        "soft_average_macro_f1": soft_f1,
        "weighted_average_macro_f1": weighted_f1,
        "blend_weight_a": blend_w,
        "member_macro_f1": member_f1,
    }


def objective_label(objective):
    return {
        "stack": "stack-logit validation macro F1",
        "soft": "soft-average validation macro F1",
        "weighted": "val-weighted soft-average macro F1",
    }[objective]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Ensemble Optuna base YAML")
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--study-name", help="Default: derived from config / output folder")
    parser.add_argument(
        "--storage",
        help="Optuna storage URL, e.g. sqlite:///optuna_lstm_p2.db",
    )
    parser.add_argument(
        "--objective",
        choices=("soft", "weighted", "stack"),
        default="stack",
        help="Primary fusion metric to maximize (default: stack for Path 2 compat)",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.n_trials < 1:
        parser.error("--n-trials must be positive")

    objective = args.objective
    objective_key = OBJECTIVE_KEYS[objective]

    base = load_config(args.config)
    validate_ensemble_config(base)
    if base.pop("grid_search", None) is not None:
        print("Ignoring grid_search; Optuna samples its own search space.")

    output_root = base.get("output_dir", "outputs/lstm_p2_ensemble")
    if args.study_name:
        study_name = args.study_name
    elif args.storage:
        study_name = f"{Path(args.config).stem}_optuna"
    else:
        study_name = next_grid_folder(f"{output_root}_optuna").name
    study_dir = Path(output_root).parent / study_name
    if not args.storage and study_dir.exists():
        raise ValueError(
            f"{study_dir} already exists; choose another --study-name or resume with --storage"
        )

    space = search_space("lstm")
    # Shortlist seeds 444 (low rho) and 777 (peak stack)
    space["seed"] = {"type": "categorical", "choices": [444, 777]}

    members = base["ensemble"]["members"]
    sampler_seed = int(base.get("seed", 444))
    also_report = [k for k in OBJECTIVE_KEYS.values() if k != objective_key]
    if objective != "weighted":
        also_report = also_report + ["blend_weight_a"]
    settings = {
        "kind": f"ensemble_{objective}",
        "study_name": study_name,
        "base_config": str(Path(args.config)),
        "model_type": "lstm",
        "n_trials": args.n_trials,
        "storage": args.storage,
        "study_dir": str(study_dir),
        "objective": objective_key,
        "objective_flag": objective,
        "direction": "maximize",
        "fusion": {
            "primary": objective,
            "cv_folds": 5 if objective == "stack" else None,
            "also_report": also_report,
            "weighted_protocol": "grid-fit blend weight on validation (21 pts)",
        },
        "members": [m["name"] for m in members],
        "sampler": {"name": "TPESampler", "seed": sampler_seed},
        "search_space": space,
        "frozen_from_base": {
            "epochs": base.get("epochs"),
            "patience": base.get("patience"),
            "batch_size_default": base.get("batch_size"),
        },
    }
    print(f"Optuna ensemble study: {study_name}; {args.n_trials} trials; output: {study_dir}")
    print(f"Base config: {args.config}; storage: {args.storage or 'in-memory'}")
    print(
        f"Objective: maximize {objective_label(objective)} "
        f"({' + '.join(m['name'] for m in members)})"
    )
    for name, spec in space.items():
        bounds = (
            spec["choices"]
            if spec["type"] == "categorical"
            else f"[{spec['low']}, {spec['high']}]" + (" log" if spec.get("log") else "")
        )
        print(f"  {name}: {bounds}")
    if args.dry_run:
        print("Preview only: no training or files written.")
        return

    try:
        import optuna
    except ImportError as exc:
        raise RuntimeError(
            "Optuna is not installed. Install requirements.txt with your training Python environment."
        ) from exc

    study_dir.mkdir(parents=True, exist_ok=bool(args.storage))
    (study_dir / "base_config.yaml").write_text(
        Path(args.config).read_text(), encoding="utf-8"
    )
    log_optuna_study_start(base, settings, study_dir)

    def objective_fn(trial):
        params = sample_params(trial, space)
        seed = int(params.pop("seed"))
        trial_dir = study_dir / f"trial_{trial.number:03d}"
        trial_dir.mkdir(parents=True, exist_ok=False)
        run_name = f"{study_name}/trial{trial.number}"
        print(f"\nTrial {trial.number}: {run_name} seed={seed}", flush=True)

        member_dirs = []
        member_metrics = {}
        for member in members:
            cfg = member_train_config(base, member, trial_dir, seed, run_name)
            cfg = apply_params(cfg, params)
            print(f"  train {member['name']} -> {cfg['output_dir']}", flush=True)
            metrics = run_training(cfg, run_name=cfg["run_name"])
            member_dirs.append(cfg["output_dir"])
            member_metrics[member["name"]] = {
                "macro_f1": metrics["best_validation"]["macro_f1"],
                "loss": metrics["best_validation"]["loss"],
                "best_epoch": metrics["best_epoch"],
                "output_dir": cfg["output_dir"],
            }

        fusion = evaluate_stack(
            member_dirs, base["data"]["validation_file"], seed=seed
        )
        summary = {
            "seed": seed,
            "params": params,
            "members": member_metrics,
            **fusion,
        }
        (trial_dir / "ensemble_metrics.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        trial.set_user_attr("seed", seed)
        trial.set_user_attr("stack_logit_cv_macro_f1", fusion["stack_logit_cv_macro_f1"])
        trial.set_user_attr("soft_average_macro_f1", fusion["soft_average_macro_f1"])
        trial.set_user_attr(
            "weighted_average_macro_f1", fusion["weighted_average_macro_f1"]
        )
        trial.set_user_attr("blend_weight_a", fusion["blend_weight_a"])
        trial.set_user_attr("output_dir", str(trial_dir))
        trial.set_user_attr(
            "validation_loss",
            float(
                np.mean([m["loss"] for m in member_metrics.values()])
            ),
        )
        print(
            f"  stack CV F1={fusion['stack_logit_cv_macro_f1']:.4f}  "
            f"soft F1={fusion['soft_average_macro_f1']:.4f}  "
            f"weighted F1={fusion['weighted_average_macro_f1']:.4f} "
            f"(w_a={fusion['blend_weight_a']:.2f})",
            flush=True,
        )
        return fusion[objective_key]

    study = optuna.create_study(
        study_name=study_name,
        storage=args.storage,
        direction="maximize",
        load_if_exists=bool(args.storage),
        sampler=optuna.samplers.TPESampler(seed=sampler_seed),
    )
    study.optimize(objective_fn, n_trials=args.n_trials)
    winner = best_trial(study)
    if winner is None:
        print("No completed trials.")
        return
    print(f"\nBest trial: {winner.number} | {objective_key} {winner.value:.4f}")
    print(f"Best params: {winner.params}")
    print(f"Best seed: {winner.user_attrs.get('seed')}")
    print(f"Best soft average F1: {winner.user_attrs.get('soft_average_macro_f1')}")
    print(
        f"Best weighted F1: {winner.user_attrs.get('weighted_average_macro_f1')} "
        f"(w_a={winner.user_attrs.get('blend_weight_a')})"
    )
    print(f"Best stack CV F1: {winner.user_attrs.get('stack_logit_cv_macro_f1')}")
    print(f"Best trial output: {winner.user_attrs['output_dir']}")
    leaderboard = {
        "study_name": study_name,
        "objective": objective_key,
        "objective_flag": objective,
        "best_trial": winner.number,
        f"best_{objective_key}": winner.value,
        "best_params": winner.params,
        "best_user_attrs": dict(winner.user_attrs),
    }
    (study_dir / "study_best.json").write_text(json.dumps(leaderboard, indent=2) + "\n")


if __name__ == "__main__":
    main()
