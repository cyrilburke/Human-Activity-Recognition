# Human Activity Recognition

EGR 444 final project by **Cyril Burke** and **Damian Lapena Vidal**.

We use smartphone accelerometer and gyroscope data to recognize six activities: walking, walking upstairs, walking downstairs, sitting, standing, and lying down. The training pipeline supports a 1D CNN, LSTM, LSTM-to-CNN hybrid, and majority-class baseline. A local web dashboard displays live phone classifications using data streamed from **Sensor Logger by Choi Tsz Hei** through HTTP Push.

We use the [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), explored in [notebooks/EDA.ipynb](notebooks/EDA.ipynb).

## Setup

Use Python 3.12 (also used by the deployment container). Open the project in VS Code with the Python and Jupyter extensions installed. From the repository root:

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

This installs the training, notebook, Weights & Biases (W&B) tracking, and Optuna tuning dependencies. If `.venv` already exists, rerun only the `pip install -r requirements.txt` line with the matching interpreter above. To log runs to W&B, sign in once with `.\.venv\Scripts\python.exe -m wandb login` on Windows or `.venv/bin/python -m wandb login` on macOS / Linux; the API key is stored in your user profile, not in this repository.

Download and extract the dataset so `data/train` and `data/test` contain the original UCI files, including `Inertial Signals`. For notebooks, select `.venv` as the kernel and use `data_dir = Path("../data")`.

## Prepare and train

Run commands from the repository root:

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.prepare_data --data-dir data
.\.venv\Scripts\python.exe -m src.train --config configs/cnn/small_cnn.yaml
.\.venv\Scripts\python.exe -m src.train --config configs/lstm/path1/baseline/lstm.yaml
.\.venv\Scripts\python.exe -m src.train --config configs/lstm_cnn/lstm_cnn.yaml
```

macOS / Linux:

```bash
.venv/bin/python -m src.prepare_data --data-dir data
.venv/bin/python -m src.train --config configs/cnn/small_cnn.yaml
.venv/bin/python -m src.train --config configs/lstm/path1/baseline/lstm.yaml
.venv/bin/python -m src.train --config configs/lstm_cnn/lstm_cnn.yaml
```

Preparation splits the official training subjects into training and validation groups using seed 444. It writes `train.npz`, `validation.npz`, `test.npz`, and the subject assignments in `data/processed/split.json`. With the supplied dataset, there are 5,667 training windows (16 subjects), 1,685 validation windows (5 subjects), and 2,947 official test windows (9 subjects). All groups are disjoint and contain every activity. The official test partition is reserved for final evaluation and is never read by training.

Every model uses the same data contract:

- `X`: float32, shape `(examples, 128, 9)`, unnormalized windows sampled at 50 Hz.
- Channels: `total_acc_x/y/z`, `body_acc_x/y/z`, `body_gyro_x/y/z`, in that order.
- Acceleration: m/s² (preparation multiplies the original UCI g values by 9.80665); gyroscope: rad/s. This matches the notebooks.
- `y`: integer class indices `0..5`, corresponding to the six activities above. Preparation subtracts one from original UCI activity IDs `1..6`.
- `subjects`: aligned participant IDs. Training requires these to check for validation leakage.

Per-channel means and standard deviations are fitted on training windows only and stored inside each model checkpoint. Pass unnormalized windows to inference; do not normalize or convert units twice. The 561 engineered features in `X_train.txt` are not used by these sequence models.

All trainable models return six logits and use cross-entropy loss. Checkpoint selection and early stopping use validation macro F1, with validation loss breaking ties. Defaults are 20 epochs maximum and patience 5; `patience: 0` disables early stopping. Results are written to each config's `output_dir`: `best_model.pt`, `history.json`, `metrics.json`, and `resolved_config.yaml`. Reusing an output directory replaces its previous run artifacts, so change it to retain separate experiments.

The hybrid retains the original LSTM → CNN order, now with temporal convolutions and a classification head. Its canonical config name is `lstm_cnn`; the old `cnn-lstm` model string remains an alias. Persistence has been replaced by a majority-class reference fitted from training labels. Ocean forecasting checkpoints are incompatible and must be retrained.

## Orientation augmentation

The original model configs remain clean baselines. For an orientation-only experiment, run:

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.train --config configs/cnn/small_cnn_rotation.yaml
```

macOS / Linux:

```bash
.venv/bin/python -m src.train --config configs/cnn/small_cnn_rotation.yaml
```

Equivalent `lstm_rotation.yaml` and `lstm_cnn_rotation.yaml` configs are provided. Each uses the same prepared data as its baseline, a separate output folder, and a distinct W&B run name. Training settings can be tuned independently; match them when measuring the effect of augmentation alone. The controlling section is:

```yaml
augmentation:
  rotation:
    enabled: true
    probability: 0.5
```

On each training read, 50% of windows are selected for a random rotation around x. The selected windows use one of these three transformations with equal probability:

| Rotation | New x | New y | New z |
|---|---|---|---|
| 90° | x | −z | y |
| 180° | x | −y | −z |
| 270° | x | z | −y |

The same rotation applies to all 128 timesteps and to all three sensor groups: total acceleration, body acceleration, and gyroscope. Paired signs/swaps preserve a proper coordinate rotation. x remains fixed, and vector magnitudes are preserved. These discrete orientations do not cover arbitrary real-world phone placement or reproduce placement-dependent changes in the motion itself.

Transforms operate on copies in physical units before the model normalizes inputs. Labels and stored arrays are unchanged; normalization is still fitted on the original training partition. The training seed controls random sampling. Standard validation, checkpoint selection, and prediction use unaugmented inputs. The shared builder also supports angular jitter (`rotation.angle_jitter_degrees`), CNN Gaussian `noise`, and LSTM `jitter`, `scale`, `magnitude_warp`, `time_warp`, and `time_mask`. All are disabled unless enabled in the recipe. CNN noise is scaled by original training standard deviations and preserves total_acc minus body_acc; LSTM jitter adds independent absolute-unit noise to each channel. They are distinct experiments. Transform order is rotation, noise, jitter, scale, magnitude warp, time warp, time mask. Resolved augmentation settings are saved in the config, checkpoint, metrics, and W&B run config. Omit the section or set `enabled: false` for a clean run.

To compare robustness, evaluate both the clean and augmented checkpoints on the same validation inputs at each fixed angle. For example, after training:

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.evaluate --checkpoint outputs/small_cnn_rotation/best_model.pt --input data/processed/validation.npz --rotation-degrees 90 --output outputs/small_cnn_rotation/validation_yz90.json
```

macOS / Linux:

```bash
.venv/bin/python -m src.evaluate --checkpoint outputs/small_cnn_rotation/best_model.pt --input data/processed/validation.npz --rotation-degrees 90 --output outputs/small_cnn_rotation/validation_yz90.json
```

Use angles `0`, `90`, `180`, and `270`, and distinct output filenames; `0` is the clean reference. Repeat for `outputs/small_cnn/best_model.pt`. This explicit check rotates every window consistently and records `input_rotation_degrees` in its JSON report. Evaluation reports are saved locally; the standalone evaluation command does not log them to W&B. Compare clean and rotated accuracy/macro F1 and per-activity errors before adding other augmentations. Reserve official test evaluation for frozen model choices.

## Predict and evaluate

Use validation inputs while developing:

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.predict --checkpoint outputs/small_cnn/best_model.pt --input data/processed/validation.npz --output outputs/small_cnn/validation_predictions.npz
```

macOS / Linux:

```bash
.venv/bin/python -m src.predict --checkpoint outputs/small_cnn/best_model.pt --input data/processed/validation.npz --output outputs/small_cnn/validation_predictions.npz
```

Prediction accepts labeled or unlabeled NPZ files with `X` in the contract above. Metadata fields `channel_names`, `channel_units`, and `class_names` are checked when present; custom files without metadata must still follow the documented ordering and units. Output contains zero-based `predictions`, original one-based `activity_ids`, `activity_names`, six-column `probabilities`, and `class_names`. Softmax scores are not calibrated confidence estimates; the majority baseline uses fixed reference logits.

The shared `src.inference.load_model` and `predict_probabilities` functions can also be used by a notebook or future webpage backend.

Once model choices are frozen, evaluate the held-out test set explicitly:

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.evaluate --checkpoint outputs/small_cnn/best_model.pt --input data/processed/test.npz --output outputs/small_cnn/test_metrics.json
```

macOS / Linux:

```bash
.venv/bin/python -m src.evaluate --checkpoint outputs/small_cnn/best_model.pt --input data/processed/test.npz --output outputs/small_cnn/test_metrics.json
```

Evaluation saves accuracy, macro F1, loss, per-class precision/recall/F1, and a confusion matrix (rows are true classes; columns are predicted classes).

## Experiments and checks

### Hyperparameter tuning with Optuna (preferred)

`src.tune` runs an Optuna study over a normal training config. Every trial calls
the same `run_training` path as `src.train` and is scored by its best validation
macro F1; the winner is the highest macro F1, with lower validation loss breaking
ties, exactly like checkpoint selection. The official test set is never used.

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.tune --config configs/cnn/small_cnn_rotation.yaml --n-trials 20 --dry-run
.\.venv\Scripts\python.exe -m src.tune --config configs/cnn/small_cnn_rotation.yaml --n-trials 20
```

macOS / Linux:

```bash
.venv/bin/python -m src.tune --config configs/cnn/small_cnn_rotation.yaml --n-trials 20 --dry-run
.venv/bin/python -m src.tune --config configs/cnn/small_cnn_rotation.yaml --n-trials 20
```

The search covers `learning_rate` (log scale, 1e-4 to 3e-3), `weight_decay` (log
scale, 1e-6 to 1e-3), and `model.dropout` (0 to 0.5). For CNN-based models
(`small_cnn`, `lstm_cnn`) it also chooses `model.hidden_channels` from 16/32/64
and `model.kernel_size` from 3/5/9. The sampler is seeded with the config's `seed`.
The LSTM profile uses learning rate 1e-5 to 1e-2, weight decay 1e-6 to 1e-2, hidden sizes 32/64/128/256, layers 1/2/3, and batch sizes 32/64/128. The majority baseline cannot be tuned.

Each study writes to a fresh folder next to the config's `output_dir`, such as
`outputs/small_cnn_rotation_optuna_1/trial_000/`, containing each trial's normal
training artifacts. When W&B is enabled, trials are logged as separate runs grouped
by study name. The command ends by printing the best parameters, validation macro
F1, and the winning trial's output folder. To resume a study later, give it a
storage database (ignored by Git); rerunning the same command adds trials to the
same study and folder:

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.tune --config configs/cnn/small_cnn_rotation.yaml --n-trials 20 --storage sqlite:///optuna.db
```

macOS / Linux:

```bash
.venv/bin/python -m src.tune --config configs/cnn/small_cnn_rotation.yaml --n-trials 20 --storage sqlite:///optuna.db
```

Use `--study-name` to choose the study (and folder) name yourself. Single-model and ensemble studies bind data hashes, configuration, search space, storage, and output directory in `study_manifest.json`. Incompatible or unverified resumes are refused; choose a fresh study name instead of mixing old and new experiments. Trial folders cannot be overwritten.

Grid search and Optuna reuse up to two immutable dataset arrays and their statistics during sequential trials, with a separate transform wrapper per trial. This avoids repeated decompression and statistics computation without saving augmented datasets. The cache is released when the sweep exits.

Ensemble stacking now evaluates with up to five subject-disjoint folds (`subject_grouped_v1`). Its scores are not directly comparable to historical window-level CV scores. Blend-weight selection on the full validation set remains optimistic; use the official test set only after freezing the finalist. The deployed LSTM checkpoints and their equal soft average are unchanged.

### Grid search

YAML configs also support grid search, which remains available but is no longer
the preferred tuning path. Each combination gets its own training run, checkpoint,
and W&B run. Start with the three-run learning-rate sweep:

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

For the full 81-run search over learning rate, weight decay, channel count, and
kernel size, use `configs/cnn/small_cnn_rotation_grid.yaml` instead. Both configs keep
rotation probability at 0.5, dropout at 0.1, batch size at 64, and seed at 444;
each run has a maximum of 50 epochs and early-stopping patience of 10. Reduce any
grid list to one value to run a smaller staged comparison. The `--dry-run` option
prints the combinations' count and destination without training or writing files.

Every sweep uses a fresh numbered folder, such as
`outputs/small_cnn_rotation_lr_grid_1`. Inside it:

- `trial_01/`, `trial_02/`, etc. hold each trial's normal training artifacts.
- `leaderboard.csv` ranks completed trials by validation macro F1, then lower
  validation loss. It includes the searched parameter values and checkpoint paths.
- `grid_results.json` records the ranking, winner, completion count, and sweep status.
- `best_model.pt` is a copy of the best completed trial's checkpoint.
- `best_config.yaml` exports the winner's resolved settings, with output redirected
  to the sweep's `retrain` subfolder to preserve the original winning trial.
- `grid_config.yaml` records the entire requested search.

The leaderboard and best checkpoint update after each completed trial. Ctrl+C
or a failed trial stops the sweep but retains completed results; there is no
automatic resume. Restarting the command creates a new sweep. Trials run
sequentially. The official test set is never used for model selection, and the
ranking reflects clean validation performance, not measured live-phone accuracy.
Evaluate finalists on rotated validation windows and separate labeled iPhone
recordings before selecting a deployment model.

The existing live model is not replaced automatically. When a sweep finishes, it
prints the receiver command for its winner. For example, replacing `_1` with the
actual sweep number if needed:

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.sensor_logger_live --checkpoint outputs/small_cnn_rotation_lr_grid_1/best_model.pt --port 8000
```

macOS / Linux:

```bash
.venv/bin/python -m src.sensor_logger_live --checkpoint outputs/small_cnn_rotation_lr_grid_1/best_model.pt --port 8000
```

Stop the old receiver before running this command. Architecture changes are read
from the checkpoint automatically. To define your own sweep, add a top-level
block to a training config:

```yaml
grid_search:
  hidden_channels: [32, 64]
  learning_rate: [0.001, 0.0005]
  model.dropout: [0.1, 0.3]
```

### Experiment tracking with W&B

Weights & Biases is installed by the setup command and enabled in the supplied model configs:

```yaml
wandb:
  enabled: true
  project: human-activity-recognition
  # entity: optional team/user
  # mode: online | offline | disabled
```

Run `wandb login` once (see Setup), then train normally. For example:

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.train --config configs/cnn/small_cnn.yaml
```

macOS / Linux:

```bash
.venv/bin/python -m src.train --config configs/cnn/small_cnn.yaml
```

Runs appear in the `human-activity-recognition` project on [wandb.ai](https://wandb.ai), where you can compare parameters and metric curves. Set `entity` to log to a team. Use `mode: offline` to record runs locally without network access (upload later with `wandb sync`). Local W&B run files go to `wandb/`, which is excluded from Git.

Each training run (including each grid-search or Optuna trial) logs:

- Configuration parameters and the runtime device.
- Training loss/accuracy and validation loss/accuracy/macro F1 at every epoch.
- Best validation macro F1 and the best epoch, as run summary values.
- The checkpoint, `history.json`, `metrics.json`, and `resolved_config.yaml` as a model artifact (set `log_artifacts: false` under `wandb` to skip the upload).

The local output folder remains the authoritative record: those files are always written, whether or not tracking is enabled. Per-class scores, the confusion matrix, training duration, and parameter count are available in `metrics.json`; they are not logged as separate W&B charts. Set `wandb.enabled: false` to save only local training outputs; no W&B account or network is needed then.

### Regression checks

Run the regression checks:

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

macOS / Linux:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Checks cover signal units/channel order, subject splits, malformed inputs, classification metrics, model gradients, training-only normalization, checkpoint reload, and inference for all models. Augmentation checks also verify rotation geometry, source-array preservation, repeatability, and separation of augmented training from clean validation.

## Live phone demo with Sensor Logger

### Web dashboard

Start the server using the command below, then open **http://localhost:8000/**
on the computer. The dashboard provides a copyable HTTP Push URL, phone setup
instructions, live sensor rates, window progress, all six model scores, and the
latest 40 predictions. Choose the computer's Wi-Fi IPv4 address if multiple
network adapters appear in the address suggestions. The URL is editable.

Start and stop recording **in Sensor Logger**; the website monitors incoming data
and cannot remotely control the phone. After about 3–4 seconds of recording,
predictions appear automatically. A recording selector separates phones and
sessions. After five seconds without data, the page marks the stream stopped and
clears its live score display. History remains available while the server runs.

The same Python process serves the dashboard and runs the actual checkpoint;
there is no frontend build or additional dependency. `GET /api/status` provides
the bounded session snapshot, polled every 500 ms, and `GET /api/setup` provides
candidate network addresses. The CNN/LSTM buttons select the actual backend model for that room. Switching clears old predictions and smoothing votes while retaining sensor buffers and calibration. `--checkpoint` and `--ensemble-config` remain single-choice debugging overrides that require a restart. Stop an existing server before starting another on
the same port. This is a trusted local-network prototype without authentication;
do not expose its port to the public internet. It does not persist recordings.

Use **Sensor Logger by Choi Tsz Hei** with its HTTP Push integration. Start the
server from the repository root; it also serves the web dashboard. No additional
packages are needed beyond the project requirements:

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.sensor_logger_live --model-config configs/live/models.yaml --port 8000
```

macOS / Linux:

```bash
.venv/bin/python -m src.sensor_logger_live --model-config configs/live/models.yaml --port 8000
```

Connect the laptop and phone to the same Wi-Fi. On Windows use `ipconfig` to find
the laptop's Wi-Fi IPv4 address. On macOS use `ipconfig getifaddr en0` (or check
System Settings → Network). On Linux use `hostname -I` or `ip -4 addr`. In Sensor Logger:

1. Enable **Accelerometer**, **Gravity**, and **Gyroscope** on the Logger screen.
2. Tap the gear icon; set motion sensor sampling frequencies to **50 Hz**.
3. Under Sensor Configuration, turn **Standardise Units & Frames ON**. Use the
   default calibrated phone sensors; leave Sensor Zoo/custom fusion off for this test.
4. Enable **HTTP Push** and enter `http://LAPTOP_IP:8000/data`, replacing
   `LAPTOP_IP` with the laptop's Wi-Fi IPv4 address. Use HTTP Push to your own
   server, not Sensor Logger Cloud streaming or MQTT.
5. Allow iOS Local Network access. Tap **Tap to Test Pushing**; expect HTTP 200.
6. Start Recording and keep the app open. The laptop prints per-sensor rates,
   buffer progress, and activity predictions after the first complete window.

If Windows Firewall asks, allow Python on your trusted private network. On macOS,
allow incoming connections for Python if prompted. On Linux, allow the port in
your firewall if one is enabled (for example `ufw` or `firewalld`). To check
connectivity, open `http://LAPTOP_IP:8000/health` in the phone's browser; the
response should say `ready`. If that fails, check the IP address, firewall, Local
Network permission, and Wi-Fi client isolation. Stop the server with Ctrl+C.

The free app batches HTTP uploads approximately once per second, independently
of the 50 Hz sensor sampling. Expect initial results after roughly 3-4 seconds
and new predictions every 25 samples (0.5 s), delivered according to upload timing. The backend uses 128 samples, a default stride of 25, a 2 s vote, and a 1 s dwell. Actual timing depends on sampling and network delivery.

Sensor Logger's calibrated iPhone acceleration and gravity are already in m/s²,
and gyroscope readings are rad/s. The adapter aligns all three sensors by their
epoch-nanosecond timestamps, reconstructs total acceleration as acceleration plus
gravity, and builds `(1,128,9)` windows. It does not apply another g conversion.
It ignores duplicate/older message IDs, separates device/session state, and
discards windows interrupted by sensor gaps over 100 ms. This local test server
keeps at most eight recent sessions per room in memory. Laptop mode saves a bounded selection of debug windows under ignored `outputs/live_debug`; pass `--debug-dir ''` to disable them. Hosted mode disables debug files.

Standardisation aligns platform conventions, not physical phone placement.
Apple's filtering is also different from UCI preprocessing. Treat the results as
a prototype until labeled iPhone trials validate them. Secure the phone near the
waist in a consistent orientation and compare 10-15 seconds each of standing,
walking, and sitting. Printed model scores are not calibrated confidence.

References: [HTTP Push protocol](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/PUSHING.md),
[units](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/UNITS.md),
[platform standardisation](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/CROSSPLATFORM.md).


## Shared architecture and deployment models

- `src/dataset.py`, `prepare_data.py`, `model.py`, `augmentation.py`, `train.py`, and `inference.py` are shared by both model families.
- `configs/cnn/`, `configs/lstm/`, and `configs/lstm_cnn/` contain training recipes. `configs/live/models.yaml` defines the web selector. Run commands from the repository root.
- `data/processed/` is one canonical participant split. `outputs/`, experiment databases, and tracking files stay local and ignored.
- `models/live/` contains only selected deployment checkpoints: the existing two LSTM specialists and `cnn_rotation.pt`. The original CNN and noise-model checkpoints remain local.
- [CNN provenance](models/live/cnn_rotation.json) records its SHA-256, source, architecture, validation metrics, and subject split. [Its training recipe](configs/cnn/rotation_finalist.yaml) writes to a new output folder; retraining is not needed to run the demo.

The CNN winner has 2,214 parameters and recorded validation macro F1 0.95791. That is not measured live-phone accuracy. Each checkpoint retains its own normalization. Models load once per process and are shared across rooms. The LSTM pair remains the default.

## Hosted container

Build with `docker build -t har-demo .`. To review the hosted flow locally:

```bash
docker run --rm -p 8080:8080 -e PUBLIC_URL=http://localhost:8080 har-demo
```

Each visitor receives a private room. The server allows five active rooms, bounds the request pool to eight threads, and serializes model inference across rooms to limit activation memory. Saturated requests return HTTP 503; clients can retry. Room activation checks capacity even for previously created links.

The CPU-only container uses `requirements-live.txt` and includes no training data or experiment outputs. Deployment remains a separate review step: `fly deploy --ha=false`, then verify one machine with `fly status`. Restarting or deploying ends in-memory rooms. The existing `fly.toml` requests 512 MB; measure real-phone traffic before changing that budget. See [demo notes](demo_log.md) for mounting and calibration.

## Project notes

- [Experiment log](experiment_log.md)
- [CNN experiments](cnn_log.md)
- [LSTM experiments](lstm_log.md)
- [Live demo and placement notes](demo_log.md)
- [Data preparation](data_preparation.md)
- Final deadline: December 10, 2026
