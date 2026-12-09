"""Tune HAR hyperparameters with Optuna; trials maximize validation macro F1 via run_training."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import uuid

from src.dataset import reuse_datasets
from src.train import load_config, next_grid_folder, run_training, tracking_run

CNN_MODELS = {"small_cnn", "lstm_cnn", "cnn-lstm"}
TRAINABLE_MODELS = CNN_MODELS | {"lstm"}
STUDY_METADATA_KEY = "har_experiment_v1"


def experiment_signature(base, space):
    """Identify experiment settings and file contents, independent of tracking."""
    config = copy.deepcopy(base)
    for key in ("output_dir", "run_name", "wandb", "grid_search"):
        config.pop(key, None)
    for key in ("train_file", "validation_file"):
        digest = hashlib.sha256()
        with Path(config["data"][key]).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        config["data"][key] = {"sha256": digest.hexdigest()}
    details = {"config": config, "search_space": space}
    encoded = json.dumps(details, sort_keys=True, separators=(",", ":"))
    return {"sha256": hashlib.sha256(encoded.encode()).hexdigest(), "details": details}


def storage_identity(storage):
    """Hash the database address without writing credentials to the manifest."""
    if storage is None:
        return None
    from sqlalchemy.engine import make_url
    url = make_url(storage)
    if url.get_backend_name() == "sqlite" and url.database not in (None, "", ":memory:"):
        url = url.set(database=str(Path(url.database).resolve()))
    return hashlib.sha256(url.render_as_string(hide_password=False).encode()).hexdigest()


def prepare_study(study, study_dir, storage, signature):
    """Bind database and outputs together; fail closed on incompatible resumes."""
    study_dir = Path(study_dir)
    manifest_path = study_dir / "study_manifest.json"
    expected = {"version": 1, "study_name": study.study_name,
                "storage": storage_identity(storage),
                "output_dir": str(study_dir.resolve()), "experiment": signature}
    saved = study.user_attrs.get(STUDY_METADATA_KEY)
    if saved is not None:
        if any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError("Study settings, data, storage, or output location changed; "
                             "use a new --study-name for a new experiment.")
        if not manifest_path.is_file():
            raise ValueError("Study output manifest is missing; restore the original outputs "
                             "or use a new --study-name.")
        if json.loads(manifest_path.read_text(encoding="utf-8")) != saved:
            raise ValueError("Output manifest does not match this database study; "
                             "use a new --study-name.")
        return
    if study.trials or study_dir.exists():
        raise ValueError("Cannot attach a new or unverified study to existing trials or outputs; "
                         "use a new --study-name and an unused output folder.")
    # The UUID also detects a database deleted and recreated at the same address.
    manifest = {**expected, "study_id": str(uuid.uuid4())}
    study_dir.mkdir(parents=True, exist_ok=False)
    with manifest_path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    study.set_user_attr(STUDY_METADATA_KEY, manifest)


def search_space(model_type):
    space = {
        "learning_rate": {"type": "float", "low": 1e-5, "high": 1e-2, "log": True},
        "weight_decay": {"type": "float", "low": 1e-6, "high": 1e-2, "log": True},
        "model.dropout": {"type": "float", "low": 0.0, "high": 0.5},
    }
    if model_type == "lstm":
        space["model.hidden_channels"] = {"type": "categorical", "choices": [32, 64, 128, 256]}
        space["model.num_layers"] = {"type": "categorical", "choices": [1, 2, 3]}
        space["batch_size"] = {"type": "categorical", "choices": [32, 64, 128]}
    if model_type in CNN_MODELS:
        space["learning_rate"].update(low=1e-4, high=3e-3)
        space["weight_decay"].update(high=1e-3)
        space["model.hidden_channels"] = {"type": "categorical", "choices": [16, 32, 64]}
        space["model.kernel_size"] = {"type": "categorical", "choices": [3, 5, 9]}
    return space


def validate_config(config):
    if not isinstance(config, dict) or not isinstance(config.get("model"), dict) or "type" not in config["model"]:
        raise ValueError("Config must contain a model section with a type")
    model_type = config["model"]["type"]
    if model_type == "majority":
        raise ValueError("Optuna tuning does not apply to the majority baseline")
    if model_type not in TRAINABLE_MODELS:
        raise ValueError(f"Unsupported model type for tuning: {model_type}")
    data = config.get("data") or {}
    for key in ("train_file", "validation_file"):
        if not data.get(key):
            raise ValueError(f"Config must set data.{key}")
        if Path(data[key]).stem == "test":
            raise ValueError("The official test set must not be used for tuning")


def sample_params(trial, space):
    params = {}
    for name, spec in space.items():
        if spec["type"] == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
    return params


def apply_params(config, params):
    config = copy.deepcopy(config)
    for name, value in params.items():
        parts = name.split(".")
        target = config
        for part in parts[:-1]:
            target = target.setdefault(part, {})
        target[parts[-1]] = value
    return config


def trial_config(base, params, study_dir, number):
    config = apply_params(base, params)
    config["output_dir"] = str(Path(study_dir) / f"trial_{number:03d}")
    run_name = f"{Path(study_dir).name}/trial{number}"
    config["run_name"] = run_name
    if (config.get("wandb") or {}).get("enabled", False):
        config["wandb"].setdefault("group", Path(study_dir).name)
    return config, run_name


def best_trial(study):
    """Highest validation macro F1, then lowest validation loss (matches checkpoint selection)."""
    import optuna
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        return None
    return max(completed, key=lambda t: (t.value, -t.user_attrs.get("validation_loss", float("inf"))))


def write_optuna_settings(study_dir, *, settings):
    """Persist study settings / search space next to trial folders."""
    study_dir = Path(study_dir)
    study_dir.mkdir(parents=True, exist_ok=True)
    path = study_dir / "optuna_settings.json"
    path.write_text(json.dumps(settings, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def log_optuna_study_start(base_config, settings, study_dir):
    """Log Optuna settings immediately before trials start (disk + W&B when enabled)."""
    path = write_optuna_settings(study_dir, settings=settings)
    print(f"Logged Optuna settings before trials: {path}", flush=True)
    wb = dict(base_config.get("wandb") or {})
    if not wb.get("enabled", False):
        return path
    wb = {**wb, "group": settings["study_name"]}
    tracking_config = {**base_config, "wandb": wb}
    run_name = f"{settings['study_name']}/settings"
    with tracking_run(tracking_config, run_name, settings) as run:
        if run is not None:
            run.summary["optuna_phase"] = "pre_study"
            run.summary["optuna_settings_path"] = str(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/lstm/path1/optuna/lstm_c2_optuna.yaml")
    parser.add_argument("--n-trials", type=int, default=20)
    parser.add_argument("--study-name", help="Default: fresh numbered name, or the config name with --storage")
    parser.add_argument("--storage", help="Optuna storage URL for resumable studies, e.g. sqlite:///optuna.db")
    parser.add_argument("--dry-run", action="store_true", help="Print the planned study without training")
    args = parser.parse_args()
    if args.n_trials < 1:
        parser.error("--n-trials must be positive")

    base = load_config(args.config)
    validate_config(base)
    if base.pop("grid_search", None) is not None:
        print("Ignoring grid_search; Optuna samples its own search space.")
    model_type = base["model"]["type"]
    output_root = base.get("output_dir", f"outputs/{model_type}")
    if args.study_name:
        study_name = args.study_name
    elif args.storage:
        study_name = f"{Path(args.config).stem}_optuna"
    else:
        study_name = next_grid_folder(f"{output_root}_optuna").name
    study_dir = Path(output_root).parent / study_name
    if not args.storage and study_dir.exists():
        raise ValueError(f"{study_dir} already exists; choose another --study-name or resume with --storage")
    space = search_space(model_type)
    sampler_seed = int(base.get("seed", 444))
    settings = {
        "kind": "single_model",
        "study_name": study_name,
        "base_config": str(Path(args.config)),
        "model_type": model_type,
        "n_trials": args.n_trials,
        "storage": args.storage,
        "study_dir": str(study_dir),
        "objective": "validation_macro_f1",
        "direction": "maximize",
        "tie_break": "lowest_validation_loss",
        "sampler": {"name": "TPESampler", "seed": sampler_seed},
        "search_space": space,
        "frozen_from_base": {
            "epochs": base.get("epochs"),
            "patience": base.get("patience"),
            "seed": base.get("seed"),
            "augmentation": base.get("augmentation"),
        },
    }

    print(f"Optuna study: {study_name}; {args.n_trials} trials; output: {study_dir}")
    print(f"Base config: {args.config} ({model_type}); storage: {args.storage or 'in-memory'}")
    print("Objective: maximize validation macro F1 (validation loss breaks ties for the winner)")
    for name, spec in space.items():
        bounds = spec["choices"] if spec["type"] == "categorical" else (
            f"[{spec['low']}, {spec['high']}]" + (" log" if spec.get("log") else ""))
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


    def objective(trial):
        config, run_name = trial_config(base, sample_params(trial, space), study_dir, trial.number)
        # Reserve the directory before run_training's exist_ok=True can reuse it.
        try:
            Path(config["output_dir"]).mkdir(exist_ok=False)
        except FileExistsError as exc:
            raise ValueError(f"Trial output already exists: {config['output_dir']}; "
                             "refusing to overwrite it. Use a new --study-name.") from exc
        print(f"\nTrial {trial.number}: {run_name}", flush=True)
        metrics = run_training(config, run_name=run_name)
        trial.set_user_attr("validation_loss", metrics["best_validation"]["loss"])
        trial.set_user_attr("output_dir", config["output_dir"])
        return metrics["best_validation"]["macro_f1"]

    signature = experiment_signature(base, space)
    study = optuna.create_study(study_name=study_name, storage=args.storage, direction="maximize",
                                load_if_exists=bool(args.storage),
                                sampler=optuna.samplers.TPESampler(seed=int(base.get("seed", 444))))
    prepare_study(study, study_dir, args.storage, signature)
    log_optuna_study_start(base, settings, study_dir)
    with reuse_datasets():
        study.optimize(objective, n_trials=args.n_trials)
    winner = best_trial(study)
    if winner is None:
        print("No completed trials.")
        return
    print(f"\nBest trial: {winner.number} | validation macro F1 {winner.value:.4f}")
    print(f"Best params: {winner.params}")
    print(f"Best trial output: {winner.user_attrs['output_dir']}")


if __name__ == "__main__":
    main()
