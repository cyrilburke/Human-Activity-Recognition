# Human Activity Recognition

EGR 444 final project by **Cyril Burke** and **Damian Lapena Vidal**.

We use smartphone accelerometer and gyroscope data to recognize six activities: walking, walking upstairs, walking downstairs, sitting, standing, and lying down. The training pipeline supports a 1D CNN, LSTM, LSTM-to-CNN hybrid, and majority-class baseline. A local web dashboard displays live phone classifications using data streamed from **Sensor Logger by Choi Tsz Hei** through HTTP Push.

We use the [UCI HAR dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones), explored in [Notebooks/EDA.ipynb](Notebooks/EDA.ipynb) and [Cyril's EDA notebook](Notebooks/cyril-EDA.ipynb).

## Setup

Open the project in VS Code with the Python and Jupyter extensions installed. From the repository root:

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
.\.venv\Scripts\python.exe -m src.train --config configs/majority.yaml
.\.venv\Scripts\python.exe -m src.train --config configs/small_cnn.yaml
.\.venv\Scripts\python.exe -m src.train --config configs/lstm.yaml
.\.venv\Scripts\python.exe -m src.train --config configs/lstm_cnn.yaml
```

macOS / Linux:

```bash
.venv/bin/python -m src.prepare_data --data-dir data
.venv/bin/python -m src.train --config configs/majority.yaml
.venv/bin/python -m src.train --config configs/small_cnn.yaml
.venv/bin/python -m src.train --config configs/lstm.yaml
.venv/bin/python -m src.train --config configs/lstm_cnn.yaml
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
.\.venv\Scripts\python.exe -m src.train --config configs/small_cnn_rotation.yaml
```

macOS / Linux:

```bash
.venv/bin/python -m src.train --config configs/small_cnn_rotation.yaml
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

Transforms operate on copies in physical units before the model normalizes inputs. Labels and stored arrays are unchanged; normalization is still fitted on the original training partition. The training seed controls random sampling. Standard validation, checkpoint selection, and prediction use unaugmented inputs. Noise and missing-data augmentation are not implemented or enabled in this experiment. Resolved augmentation settings are saved in the config, checkpoint, metrics, and W&B run config. Omit the section or set `enabled: false` for a clean run.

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
.\.venv\Scripts\python.exe -m src.tune --config configs/small_cnn_rotation.yaml --n-trials 20 --dry-run
.\.venv\Scripts\python.exe -m src.tune --config configs/small_cnn_rotation.yaml --n-trials 20
```

macOS / Linux:

```bash
.venv/bin/python -m src.tune --config configs/small_cnn_rotation.yaml --n-trials 20 --dry-run
.venv/bin/python -m src.tune --config configs/small_cnn_rotation.yaml --n-trials 20
```

The search covers `learning_rate` (log scale, 1e-4 to 3e-3), `weight_decay` (log
scale, 1e-6 to 1e-3), and `model.dropout` (0 to 0.5). For CNN-based models
(`small_cnn`, `lstm_cnn`) it also chooses `model.hidden_channels` from 16/32/64
and `model.kernel_size` from 3/5/9. The sampler is seeded with the config's `seed`.
The majority baseline cannot be tuned.

Each study writes to a fresh folder next to the config's `output_dir`, such as
`outputs/small_cnn_rotation_optuna_1/trial_000/`, containing each trial's normal
training artifacts. When W&B is enabled, trials are logged as separate runs grouped
by study name. The command ends by printing the best parameters, validation macro
F1, and the winning trial's output folder. To resume a study later, give it a
storage database (ignored by Git); rerunning the same command adds trials to the
same study and folder:

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.tune --config configs/small_cnn_rotation.yaml --n-trials 20 --storage sqlite:///optuna.db
```

macOS / Linux:

```bash
.venv/bin/python -m src.tune --config configs/small_cnn_rotation.yaml --n-trials 20 --storage sqlite:///optuna.db
```

Use `--study-name` to choose the study (and folder) name yourself.

### Grid search

YAML configs also support grid search, which remains available but is no longer
the preferred tuning path. Each combination gets its own training run, checkpoint,
and W&B run. Start with the three-run learning-rate sweep:

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.train --config configs/small_cnn_rotation_lr_grid.yaml --dry-run
.\.venv\Scripts\python.exe -m src.train --config configs/small_cnn_rotation_lr_grid.yaml
```

macOS / Linux:

```bash
.venv/bin/python -m src.train --config configs/small_cnn_rotation_lr_grid.yaml --dry-run
.venv/bin/python -m src.train --config configs/small_cnn_rotation_lr_grid.yaml
```

For the full 81-run search over learning rate, weight decay, channel count, and
kernel size, use `configs/small_cnn_rotation_grid.yaml` instead. Both configs keep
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
.\.venv\Scripts\python.exe -m src.train --config configs/small_cnn.yaml
```

macOS / Linux:

```bash
.venv/bin/python -m src.train --config configs/small_cnn.yaml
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

Start the receiver using the command below, then open **http://localhost:8000/**
on the computer. The dashboard provides a copyable HTTP Push URL, phone setup
instructions, live sensor rates, window progress, all six model scores, and the
latest 30 predictions. Choose the computer's Wi-Fi IPv4 address if multiple
network adapters appear in the address suggestions. The URL is editable.

Start and stop recording **in Sensor Logger**; the website monitors incoming data
and cannot remotely control the phone. After about 3–4 seconds of recording,
predictions appear automatically. A recording selector separates phones and
sessions. After five seconds without data, the page marks the stream stopped and
clears its live score display. History remains available while the server runs.

The same Python process serves the dashboard and runs the actual checkpoint;
there is no frontend build or additional dependency. `GET /api/status` provides
the bounded session snapshot, polled every 500 ms, and `GET /api/setup` provides
candidate network addresses. Change `--checkpoint` to select a different model
and restart the receiver. Stop an existing receiver before starting another on
the same port. This is a trusted local-network prototype without authentication;
do not expose its port to the public internet. It does not persist recordings.

Use **Sensor Logger by Choi Tsz Hei** with its HTTP Push integration. Start the
receiver from the repository root; it also serves the web dashboard. No additional
packages are needed beyond the project requirements:

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.sensor_logger_live --checkpoint outputs/small_cnn/best_model.pt --port 8000
```

macOS / Linux:

```bash
.venv/bin/python -m src.sensor_logger_live --checkpoint outputs/small_cnn/best_model.pt --port 8000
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
Network permission, and Wi-Fi client isolation. Stop the receiver with Ctrl+C.

The free app batches HTTP uploads approximately once per second, independently
of the 50 Hz sensor sampling. Expect initial results after roughly 3-4 seconds
and subsequent results roughly once per second. The backend uses 128 samples and
a default stride of 50. Actual timing depends on sampling and network delivery.

Sensor Logger's calibrated iPhone acceleration and gravity are already in m/s²,
and gyroscope readings are rad/s. The adapter aligns all three sensors by their
epoch-nanosecond timestamps, reconstructs total acceleration as acceleration plus
gravity, and builds `(1,128,9)` windows. It does not apply another g conversion.
It ignores duplicate/older message IDs, separates device/session state, and
discards windows interrupted by sensor gaps over 100 ms. This local test server
keeps at most eight recent sessions in memory and does not save recordings.

Standardisation aligns platform conventions, not physical phone placement.
Apple's filtering is also different from UCI preprocessing. Treat the results as
a prototype until labeled iPhone trials validate them. Secure the phone near the
waist in a consistent orientation and compare 10-15 seconds each of standing,
walking, and sitting. Printed model scores are not calibrated confidence.

References: [HTTP Push protocol](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/PUSHING.md),
[units](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/UNITS.md),
[platform standardisation](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/CROSSPLATFORM.md).

## Project notes

- [Experiment log](experiment_log.md)
- Final deadline: December 10, 2026

---

## Notes for the final rewrite

Added 2026-12-06. Items in this README that are wrong, stale, or missing, to fix when the project is rewritten. Nothing above has been changed for these yet.

**Broken or outdated paths**

- `Notebooks/cyril-EDA.ipynb` is not in the repo. The folder is `notebooks/` (lowercase) and only `EDA.ipynb` is tracked.
- Config paths moved. `configs/majority.yaml`, `configs/lstm.yaml`, `configs/lstm_cnn.yaml`, and `configs/small_cnn*.yaml` are now under `configs/cnn/`, `configs/lstm-cnn/`, and `configs/damian-lstm/`. The majority baseline config no longer exists.
- Output paths like `outputs/small_cnn/best_model.pt` are examples from earlier runs; check they still exist before relying on them.
- `experiment_log.md` is linked, but `lstm_log.md` (LSTM experiment history) is not.

**Platform**

- Every command is PowerShell-only. macOS (`.venv/bin/python`, `python3 -m venv`, `ipconfig getifaddr en0`) is missing.
- Setup does not state a Python version. The hosted server uses Python 3.12.
- The phone steps cover iPhone only (Local Network permission, iOS settings). Android is not covered.

**Live demo: now out of date**

- The hosted site at motion-lab.fly.dev exists and is public. The text calls the server a "trusted local-network prototype" and says not to expose its port. That is still true for the laptop server only. The hosted section is missing entirely.
- The default live model is the soft-average LSTM pair (`configs/damian-lstm/live/lstm_finalist_soft.yaml`), not the `small_cnn` checkpoint used in the example commands.
- The dashboard description ("all six model scores", "latest 30 predictions") predates the current page: the 20-second strip, raw score bars, mount check, rest check, calibration button, and the room system.
- Timing is out of date. Scoring is every 0.5 s (stride 25), with a 2 s majority vote and a 1 s switch delay. The text says a stride of 50 and results about once per second.
- The setup steps predate the current flow: one pass in Settings, the QR code on the hosted page, and the mount and calibration guidance.
- The "Standardisation" and "Tap to Test Pushing" steps may have changed in the Sensor Logger app. Verify on a phone before the final version.
- The live pipeline's post-processing (vote, dwell, rest check, axis remap for the belt mount, calibration) is described only in `demo_log.md`. The README should link there, not repeat it.

**Terminology**

- The README used "receiver" for the program that takes phone data and runs the model. The code, dashboard, and this log now call it the "server". The original wording was restored on 2026-12-06 for the rewrite, so decide which term to keep and make the README, dashboard, and code match.

**Missing overall**

- No section on deployment (`fly deploy --ha=false`, the restart-ends-rooms warning, `Dockerfile`, `fly.toml`, `requirements-live.txt`, `models/live/`).
- `requirements.txt` now includes `segno` (QR code). The README does not mention it.
- The phone-placement guidance (belt front, left of belly button, screen out) is missing from the README.

**Unverified claims to recheck**

- "Windows with gaps over 100 ms discarded" and the 128-sample window size in the adapter notes. Confirm against `src/sensor_logger_live.py`.
- Dataset counts (5,667 / 1,685 / 2,947 windows). Confirm against a fresh `src.prepare_data` run.
