# Human Activity Recognition

EGR 444 final project by **Cyril Burke** and **Damian Lapena Vidal**, University of Rhode Island.

We recognize six activities from smartphone accelerometer and gyroscope data: walking, walking upstairs, walking downstairs, sitting, standing, and lying down. We train on the [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) and run the trained models live on a phone worn at the waist, streaming from **Sensor Logger by Choi Tsz Hei**.

> **Live demo:** [https://motion-lab.fly.dev](https://motion-lab.fly.dev)

**If you are READING this, go give Drew a high-five!**

## Results

Scores on the official UCI test set (9 subjects, 2,947 windows), never used for model selection:

| Model | Test accuracy | Test macro F1 | Parameters | Details |
|---|---|---|---|---|
| **LSTM** (default live model): soft average of two specialists, scale and magnitude warp | 0.921 | **0.922** | 549,900 (2 × 274,950) | [LSTM log](lstm_log.md) |
| **CNN**: small 1D CNN trained with rotation augmentation | 0.897 | **0.896** | 2,214 | [CNN log](cnn_log.md) |

## Project documents

- [Data preparation](data_preparation.md): UCI layout, unused features, and the leakage-safe subject split.
- [LSTM experiments](lstm_log.md): Paths 1 to 3, Optuna studies, ensembles, and the official test.
- [CNN experiments](cnn_log.md): baseline, rotation augmentation, grid search, and the official test.
- [Live demo notes](demo_log.md): phone placement, axis remap, calibration, smoothing, the dashboard, and hosting.
- [Exploratory data analysis](notebooks/EDA.ipynb).

## Repository layout

```text
Human-Activity-Recognition/
├── README.md                  This page
├── data_preparation.md        How the UCI data is split and prepared
├── lstm_log.md                LSTM experiments, from baseline to the finalist
├── cnn_log.md                 CNN experiments, from baseline to the finalist
├── demo_log.md                Live demo decisions, testing, and hosting
├── requirements.txt           Everything: training, notebook, tuning, live demo
├── requirements-live.txt      Live server only (used by the Dockerfile)
├── Dockerfile                 Container for the hosted site
├── fly.toml                   Fly.io settings for motion-lab.fly.dev
├── notebooks/
│   └── EDA.ipynb              Exploratory data analysis
├── configs/
│   ├── cnn/                   CNN configs: baseline, rotation, noise, jitter, grid searches
│   ├── lstm/          
    │   └── path1/             LSTM baseline, single augmentations, combinations, Optuna, test runs
│   │   ├── path2/             LSTM specialists, two-model ensembles, ensemble Optuna
│   │   └── path3/             Soft and weighted ensemble Optuna
│   └── live/models.yaml       Models offered in the live LSTM / CNN switch
├── models/live/               Deployed checkpoints
│   ├── lstm_scale.pt          LSTM specialist 1 (scale augmentation)
│   ├── lstm_magnitude_warp.pt LSTM specialist 2 (magnitude warp augmentation)
│   └── cnn_rotation.pt        CNN (rotation augmentation)
├── src/
│   ├── prepare_data.py        Builds train / validation / test from the UCI files
│   ├── dataset.py             Loads windows and checks the data contract
│   ├── model.py               CNN, LSTM, and majority baseline
│   ├── augmentation.py        Rotation, noise, jitter, scale, warps, time mask
│   ├── train.py               Training and grid search
│   ├── tune.py                Optuna for one model
│   ├── tune_ensemble.py       Optuna for two-model LSTM ensembles
│   ├── ensemble_eval.py       Scores LSTM ensembles (soft, weighted, stack)
│   ├── evaluate.py            Metrics and confusion matrix for a checkpoint
│   ├── predict.py             Predictions for a file of windows
│   ├── inference.py           Loads checkpoints and returns class scores
│   ├── plot_aug_ladder.py     Plots for the LSTM augmentation checks
│   ├── sensor_logger_live.py  Live server: receives phone data, serves the dashboard
│   ├── live_models.py         Loads the live models once and shares them
│   ├── live_rooms.py          Private rooms on the hosted site
│   ├── live_postprocess.py    Axis remap, calibration, vote, rest check
│   └── web/                   Dashboard page, styles, script, placement drawing
└── tests/                     Unit tests
```

Not in Git (created locally): `data/` (the UCI files and `data/processed/`), `outputs/` (training runs), `wandb/`, and Optuna databases (`optuna*.db`).

## Try the live demo

### Hosted site (no install)

1. Open [motion-lab.fly.dev](https://motion-lab.fly.dev) on a laptop. Each visitor gets a private room with its own push URL.
2. Follow the setup guide on the page.
3. The page switches to the live view once data arrives.

### On your own laptop

The laptop server runs the same page and models on your Wi-Fi. Complete [Setup](#setup) first (no dataset needed), then start the server from the repository root.

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.sensor_logger_live --port 8000
```

macOS / Linux:

```bash
.venv/bin/python -m src.sensor_logger_live --port 8000
```

Open **http://localhost:8000/** on the laptop and follow the same setup guide.   

To look up the laptop's Wi-Fi IPv4 address yourself:

> - Windows: `ipconfig`
> - macOS: `ipconfig getifaddr en0`, or System Settings → Network
> - Linux: `hostname -I` or `ip -4 addr`

Press Ctrl+C to stop the server.

The laptop server is meant for your own Wi-Fi only. It has no login, so never open its port to the internet. Recordings stay in memory and are gone when the server stops. For offline checks it saves a few raw windows to `outputs/live_debug`; add `--debug-dir ''` to turn that off.

Useful options (`--help` lists all):

| Option | Default | Meaning |
|---|---|---|
| `--model-config` | `configs/live/models.yaml` | Models offered in the switch |
| `--checkpoint` | none | Try one checkpoint, such as a sweep winner. It replaces the CNN or LSTM entry of the same type and becomes the default |
| `--ensemble-config` | none | Try other LSTM specialists from an ensemble YAML |
| `--stride` | 25 | Samples between predictions |
| `--vote-seconds` | 2.0 | Vote span (0 = raw windows) |
| `--dwell-seconds` | 1.0 | How long a new label must win before it is shown |
| `--feedback-url` | `FEEDBACK_URL` | Form shown as "Report an issue" |

### How the server reads Sensor Logger

With **Standardise Units & Frames** on, Sensor Logger sends acceleration and gravity in m/s² and gyroscope in rad/s on both iPhone and Android. The server aligns the three sensors by timestamp, rebuilds total acceleration as acceleration plus gravity, and builds `(1, 128, 9)` windows in the training channel order. It ignores repeated messages, keeps each phone recording separate, and drops windows that span a sensor gap over 100 ms.

References: [HTTP Push protocol](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/PUSHING.md), [units](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/UNITS.md), [platform standardisation](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/CROSSPLATFORM.md).

## Setup

Use Python 3.12 (the same version as the hosted container). From the repository root:

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

This installs training, notebooks, Weights & Biases (W&B), Optuna, and `segno` (QR codes). The live demo only needs the files in `models/live/`; the dataset is needed only for training and evaluation.

For training, download the UCI HAR dataset and extract it so `data/train` and `data/test` hold the original files, including `Inertial Signals`. For the notebook, select `.venv` as the kernel.

## Prepare and train

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.prepare_data --data-dir data
.\.venv\Scripts\python.exe -m src.train --config configs/cnn/small_cnn.yaml
.\.venv\Scripts\python.exe -m src.train --config configs/lstm/path1/baseline/lstm.yaml
```

macOS / Linux:

```bash
.venv/bin/python -m src.prepare_data --data-dir data
.venv/bin/python -m src.train --config configs/cnn/small_cnn.yaml
.venv/bin/python -m src.train --config configs/lstm/path1/baseline/lstm.yaml
```

Preparation splits the official training subjects into training and validation groups by subject (seed 444) and writes `train.npz`, `validation.npz`, `test.npz`, and `split.json` to `data/processed/`. That gives 5,667 training windows (16 subjects), 1,685 validation windows (5 subjects), and 2,947 test windows (9 subjects). The groups share no subjects, and training never reads the test set. See [data_preparation.md](data_preparation.md).

Shared by every model:

- `X`: float32, shape `(examples, 128, 9)`, unnormalized windows at 50 Hz.
- Channels, in order: `total_acc_x/y/z`, `body_acc_x/y/z`, `body_gyro_x/y/z`.
- Units: acceleration in m/s² (UCI g values times 9.80665), gyroscope in rad/s.
- `y`: class indices `0..5` (UCI activity IDs minus one).
- `subjects`: participant IDs, used to check for validation leakage.

Each checkpoint stores its own per-channel mean and standard deviation, fitted on training windows only. Pass unnormalized windows to inference. The 561 engineered features in `X_train.txt` are NOT used.

Model types are `small_cnn`, `lstm`, and `majority`. The majority baseline always predicts the most common training activity. The CNN and LSTM return six logits and train with cross-entropy. Checkpoint selection and early stopping use validation macro F1, with validation loss breaking ties. Each run writes `best_model.pt`, `history.json`, `metrics.json`, and `resolved_config.yaml` to the config's `output_dir`. Reusing an output folder replaces its previous run, so give every experiment its own folder and W&B run name.

Training configs (YAML files, one per run):

- `configs/cnn/`: CNN baseline, rotation, noise, jitter, and grid searches. `rotation_finalist.yaml` retrains the live CNN.
- `configs/lstm/path1/` to `path3/`: LSTM baseline, single augmentations, combinations, Optuna studies, specialists, and ensembles, as described in [lstm_log.md](lstm_log.md).
- `configs/live/models.yaml`: the models offered in the live switch.

## Augmentation

Augmentation makes small random changes to training windows so the models see more variety than the 16 training subjects provide. Defaults are shown in brackets.

- **Rotation:** turns the phone 90°, 180°, or 270° around its x axis, which stays fixed. The same turn is applied to every timestep and all three sensor groups, so vector lengths do not change. Optional `angle_jitter_degrees` adds up to ±45° on top (the CNN tried ±10°). Mimics the phone sitting in the pocket or belt in a different orientation.
- **Noise** (CNN): adds small Gaussian sensor noise [25% of windows, 0.5% of each channel's training spread]. Total and body acceleration get the same noise, so the gravity part between them is unchanged.
- **Jitter** (LSTM): adds independent Gaussian noise to every sample [standard deviation 0.02].
- **Scale:** multiplies the whole window by one random factor [0.9 to 1.1]. Mimics people moving more or less intensely.
- **Magnitude warp:** multiplies the window by a smooth random curve around 1 [sigma 0.2, 4 knots], so intensity rises and falls within the window.
- **Time warp:** smoothly speeds up and slows down time, then resamples back to 128 samples [sigma 0.2, 4 knots]. Mimics a faster or slower pace.
- **Time mask:** sets short stretches of the window to zero [2 spans of up to 12 samples]. Teaches the model not to rely on one moment.

Unless stated otherwise, each one is applied to 50% of windows.

**What each model used:**

| Model | Tried                                                                            | Final model                                                          |
| ----- | -------------------------------------------------------------------------------- | -------------------------------------------------------------------- |
| CNN   | rotation, rotation with ±10° angle jitter, and both of those plus noise          | rotation (50% of windows)                                            |
| LSTM  | rotation, jitter, scale, magnitude warp, time warp, time mask, and pairs of them | two specialists averaged: one with scale and one with magnitude warp |

Details and scores are in [cnn_log.md](cnn_log.md) and [lstm_log.md](lstm_log.md).

**Shared by both models** (`src/augmentation.py`):

- One `augmentation:` section in each training config turns each transform on and sets its values. Everything is off unless enabled.
- When several are enabled they always run in the same order: rotation, noise, jitter, scale, magnitude warp, time warp, time mask.
- They work on copies of the raw windows, in m/s² and rad/s. The model normalizes its input as its first step, using the training mean and standard deviation stored in its checkpoint. The saved data and labels are never changed.
- Only training uses them. Validation, checkpoint selection, testing, and the live demo always use clean windows.
- The training seed makes the random choices repeatable, and the resolved settings are saved in the checkpoint, `metrics.json`, `resolved_config.yaml`, and the W&B run.
- `src.evaluate --rotation-degrees` scores a checkpoint on validation windows turned by a fixed angle, to check how well it handles a rotated phone.

## Predict and evaluate

Two commands use a trained checkpoint (`.pt` file) on a file of windows (`.npz`):

- `**src.predict**` says what the model thinks each window is. Use it to look at the model's answers.
- `**src.evaluate**` compares those answers with the true labels and scores the model. Use it to measure how good the model is.

Both take the same three options:

| Option | What to give it |
|---|---|
| `--checkpoint` | The trained model: a `best_model.pt` from a training run, or one of the files in `models/live/` |
| `--input` | The windows to run on: `data/processed/validation.npz` while developing, `data/processed/test.npz` only for a final, frozen model |
| `--output` | Where to save the result |

The examples below use the CNN that ships in the repo, so they work right after [Prepare and train](#prepare-and-train) has created `data/processed/`. To run your own, replace the checkpoint with its `best_model.pt`.

### See the model's answers

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.predict --checkpoint models/live/cnn_rotation.pt --input data/processed/validation.npz --output outputs/cnn_rotation/validation_predictions.npz
```

macOS / Linux:

```bash
.venv/bin/python -m src.predict --checkpoint models/live/cnn_rotation.pt --input data/processed/validation.npz --output outputs/cnn_rotation/validation_predictions.npz
```

The saved file has one row per window:

- `activity_names`: the predicted activity, such as `WALKING`.
- `probabilities`: the six model scores. These are softmax outputs, not a measured confidence.
- `predictions` (0 to 5) and `activity_ids` (1 to 6, the UCI numbering): the same answer as numbers.

### Score the model

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.evaluate --checkpoint models/live/cnn_rotation.pt --input data/processed/test.npz --output outputs/cnn_rotation/test_metrics.json
```

macOS / Linux:

```bash
.venv/bin/python -m src.evaluate --checkpoint models/live/cnn_rotation.pt --input data/processed/test.npz --output outputs/cnn_rotation/test_metrics.json
```

It prints `Accuracy: 0.8968; macro F1: 0.8955`, the CNN row of [Results](#results). The saved JSON adds the loss, precision, recall and F1 for each activity, and a confusion matrix (rows are the true activity, columns the predicted one).

The LSTM finalist is two models averaged, so it is scored with `src.ensemble_eval --config <ensemble config>` instead, using a file from `configs/lstm/path2/ensembles/`.

## Tuning and tracking

Three optional tools. All of them pick models by validation macro F1 and never touch the test set.

| Tool                                 | Use it to                                        | Command                                |
| ------------------------------------ | ------------------------------------------------ | -------------------------------------- |
| [Optuna](#optuna)                    | Automate HPO                                     | `src.tune`                             |
| [Grid search](#grid-search)          | Try every combination of a few values you choose | `src.train` with a `grid_search` block |
| [Weights & Biases](#weights--biases) | Compare runs in charts online                    | Turned on in each config               |

### Optuna

**What it is for.** Optuna tries different settings, learns from each result, and keeps the best one. Each attempt (a trial) is a normal training run.

**What it searches.** Learning rate, weight decay, and dropout for every model; also channels and kernel size for the CNN, and hidden size, layers, and batch size for the LSTM.

**Run it.** `--dry-run` shows the plan without training. `--storage` saves the study so you can stop and resume it.

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.tune --config configs/cnn/small_cnn_rotation.yaml --n-trials 20 --dry-run
.\.venv\Scripts\python.exe -m src.tune --config configs/cnn/small_cnn_rotation.yaml --n-trials 20 --storage sqlite:///optuna.db
```

macOS / Linux:

```bash
.venv/bin/python -m src.tune --config configs/cnn/small_cnn_rotation.yaml --n-trials 20 --dry-run
.venv/bin/python -m src.tune --config configs/cnn/small_cnn_rotation.yaml --n-trials 20 --storage sqlite:///optuna.db
```

**What you get.** A new folder such as `outputs/small_cnn_rotation_optuna_1/`, with one `trial_000/`, `trial_001/`, ... subfolder per trial. The command ends by printing the best settings and the folder of the winning trial.

**Tips.**

- Run the same command again to add trials to a saved study. It refuses to resume if the data or settings changed (checked by `study_manifest.json`); use a new `--study-name` instead.
- `src.tune_ensemble` does the same for two-model LSTM ensembles (`--objective stack`, `soft`, or `weighted`).

### Grid search

**What it is for.** Training every combination of a short list of values, when you already know what to compare.

**Set it up.** Add a `grid_search` block to a training config. This example trains 3 × 2 = 6 runs:

```yaml
grid_search:
  learning_rate: [0.001, 0.0003, 0.0001]
  model.dropout: [0.1, 0.3]
```

**Run it** with the normal training command. `--dry-run` shows how many runs it will train without training.

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.train --config configs/cnn/small_cnn_rotation_lr_grid.yaml --dry-run
.\.venv\Scripts\python.exe -m src.train --config configs/cnn/small_cnn_rotation_lr_grid.yaml
```

macOS / Linux:

```bash
.venv/bin/python -m src.train --config configs/cnn/small_cnn_rotation_lr_grid.yaml --dry-run
.venv/bin/python -m src.train --config configs/cnn/small_cnn_rotation_lr_grid.yaml
```

**What you get.** A new numbered folder with:

- one subfolder per run
- `leaderboard.csv`: every run ranked by validation macro F1
- `best_model.pt` and `best_config.yaml`: the winner
- `grid_results.json`: the full summary

**Tip.** To try the winner live, start the laptop server with `--checkpoint <folder>/best_model.pt`.

### Weights & Biases

**What it is for.** Weights & Biases (W&B) shows every training run online, so you can compare learning curves and settings side by side. It is optional: the local output folder always has the full record.

**Set up your API key once:**

1. Create a free account at [wandb.ai](https://wandb.ai).
2. Sign in from the repository root:
   - Windows: `.\.venv\Scripts\python.exe -m wandb login`
   - macOS / Linux: `.venv/bin/python -m wandb login`
3. It prints a link to create your API key ([wandb.ai/authorize](https://wandb.ai/authorize)). Copy the key, paste it at the prompt (it stays hidden), and press Enter.

The key is saved in your user profile, outside the repository. It is never committed. On a shared computer, set it for the current terminal only instead:

- Windows (PowerShell): `$env:WANDB_API_KEY = "your-key"`
- macOS / Linux: `export WANDB_API_KEY="your-key"`

**Turn it on or off** in the `wandb` section of a training config. The supplied configs log to the project `human-activity-recognition`:

```yaml
wandb:
  enabled: true        # false = no W&B, no account needed
  project: human-activity-recognition
  # mode: offline      # log locally now, upload later with `wandb sync`
```

**What you get.** Each run (including every Optuna and grid search trial) logs its settings, training and validation curves for every epoch, its best validation macro F1, and its output files.

**Optional:** new to W&B? Our classmates' [W&B workshop](https://github.com/imdwii/weights-and-biases-workshop) walks through the basics.

## Tests

The tests check the code, not the models' scores. They use small made-up windows, so they need no dataset and finish in under a minute.

**Run all of them** from the repository root:

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

macOS / Linux:

```bash
.venv/bin/python -m unittest discover -s tests
```

The last line should read `OK`. Add `-v` to see each test by name.

**Run one file** by adding `-p` and its name, for example `-p "test_live_rooms.py"`.

| File | What it checks |
|---|---|
| `test_har.py` | Data contract, subject split, every model type, checkpoint save and reload, prediction |
| `test_augmentation.py`, `test_cnn_augmentation.py` | Augmentation geometry, and that training never changes the saved data or the clean validation set |
| `test_grid_search.py` | Grid search folders, ranking, and recovery after an interrupted run |
| `test_tracking_and_tune.py` | W&B logging (offline) and Optuna settings |
| `test_integration.py` | LSTM and CNN working together: shared memory, model switching, ensemble scoring |
| `test_sensor_logger_live.py` | Reading Sensor Logger data: units, timestamp alignment, separate recordings |
| `test_live_postprocess.py` | Axis remap, calibration, vote, rest check, placement check |
| `test_live_rooms.py`, `test_hosted_routes.py` | Private rooms on the hosted site, the QR code, and the push URL page |
| `test_dashboard.py` | The dashboard page and its live updates |

## Deployment

The public site, [motion-lab.fly.dev](https://motion-lab.fly.dev), runs on [Fly.io](https://fly.io) as the app `motion-lab`. It runs the same live server as the laptop, in hosted mode: every visitor gets a private room.

### What gets deployed

| File | Role |
|---|---|
| `Dockerfile` | Builds the server image: Python 3.12, CPU-only PyTorch, `requirements-live.txt`, `src/`, `configs/live/`, and `models/live/`. No training data or outputs. |
| `fly.toml` | Fly.io settings: one always-on `shared-cpu-1x` machine with 512 MB, the site address (`PUBLIC_URL`), and the "Report an issue" form (`FEEDBACK_URL`) |
| `configs/live/models.yaml` | The models offered in the LSTM / CNN switch |
| `models/live/` | Their checkpoints: `lstm_scale.pt` and `lstm_magnitude_warp.pt` (the LSTM pair) and `cnn_rotation.pt` (the CNN) |

To change the live models, update `configs/live/models.yaml` and `models/live/`, then deploy.

### Deploy

1. Install the [Fly CLI](https://fly.io/docs/flyctl/install/) (Windows, macOS, and Linux) and sign in with `fly auth login`. Your Fly account needs access to the `motion-lab` app.
2. From the repository root, deploy and check:
   ```bash
    fly deploy --ha=false --remote-only
    fly status
   ```

    `--ha=false` keeps a single machine, because all rooms live in one process. `--remote-only` builds the image on Fly.io, so Docker is not needed on your computer.
3. `fly status` should list one machine. If it lists two, run `fly scale count 1`.

**Deploying or restarting ends every open room**, because rooms live in memory. Never deploy during a demo.

### Limits on the hosted site

- **Five rooms in use at once.** A room counts while its page is open or its phone sent data in the last 2 minutes. Rooms unused for 30 minutes are removed. When all five are in use, a new visitor sees "Motion Lab is full right now" (HTTP 503) and can try again in a minute.
- **Eight requests handled at the same moment.** A request is one phone upload (about once a second) or one page update (twice a second), so a busy room sends about three a second. Each takes a few milliseconds, so they rarely overlap. A 9th request arriving while 8 are in progress is turned away instead of waiting; the cap keeps a traffic burst from using up the 512 MB and crashing every room.
- **Each room picks its own model** (LSTM or CNN), and keeps its own phone data, calibration, and votes. The model files are loaded once and shared by all rooms. Only the scoring takes turns: if two rooms need a prediction at the same moment, one waits a few milliseconds.
- **Private links.** Each push URL ends in the room's code. Anyone with that link can see that room's live view.

### Try the hosted mode on your computer

Needs Docker (Docker Desktop on Windows and macOS, Docker Engine on Linux). Same commands everywhere:

```bash
docker build -t har-demo .
docker run --rm -p 8080:8080 -e PUBLIC_URL=http://localhost:8080 har-demo
```

Then open http://localhost:8080. This checks the hosted pages and rooms before deploying. `PUBLIC_URL` is the address printed in every push URL and QR code, and `localhost` always means "this same device", so a phone would look for the server on itself and no data would arrive. To stream from a phone, use the [laptop server](#on-your-own-laptop): its push URL uses the laptop's Wi-Fi address.
