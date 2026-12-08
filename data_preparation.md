# Data preparation

Most of the hard work was already done by the [UCI HAR](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) data providers. They recorded 30 volunteers on a waist-mounted Samsung Galaxy S II, filtered the phone signals, cut them into 2.56 s windows (128 samples at 50 Hz, 50% overlap), labeled six activities, tagged each window with a subject ID, and published an official train/test subject split (about 70% / 30% of volunteers). This note explains what we inherit from them, what we skip, and the thin layer we still run before training.

This assumes the UCI files are already under `data/train` and `data/test` (including `Inertial Signals`). Download and local layout belong in the [README.md](README.md), not here. Our own EDA lives in [Notebooks/EDA.ipynb](Notebooks/EDA.ipynb).

## What's in the `data/` folder

### Provider files at the root of `data/`

These come with the UCI zip. We keep them for reference; preparation does not load them.

- `README.txt`: provider dataset readme (experiment setup, file list, units, license/citation). This is UCI's file, not the project README.
- `activity_labels.txt`: maps class IDs `1..6` to names (`WALKING`, `WALKING_UPSTAIRS`, `WALKING_DOWNSTAIRS`, `SITTING`, `STANDING`, `LAYING`).
- `features.txt`: names of all 561 engineered features (one per line). Column labels for `X_train.txt` / `X_test.txt`.
- `features_info.txt`: how those 561 features were built (filters, body vs gravity, jerk, FFT, and the summary stats).

### Official partitions: `data/train/` and `data/test/`

Same layout in both folders (`*_train.txt` vs `*_test.txt`).

**We use**

- `Inertial Signals/`: nine channel files, each row a 128-sample window at 50 Hz.
  - `total_acc_{x,y,z}_*.txt`: total acceleration in g
  - `body_acc_{x,y,z}_*.txt`: body acceleration in g (gravity removed by the providers)
  - `body_gyro_{x,y,z}_*.txt`: angular velocity in rad/s
- `y_*.txt`: activity ID per window (`1..6`)
- `subject_*.txt`: volunteer ID per window (`1..30`)

**We do not use**

- `X_*.txt`: the 561-feature vectors. They target classical feature-based classification. Our models are sequence models, so we keep the raw time series in `Inertial Signals` instead of collapsing each window into a static vector.

The official training and test volunteers are already disjoint, which is the main leakage control for the dataset.

### What we write: `data/processed/`

Created by `src.prepare_data` (see below). The `.npz` files are compressed NumPy archives: each one stores named arrays you can load with `np.load`. Ours hold `X` (windows), `y` (labels `0..5`), `subjects`, plus channel/class metadata.

- `train.npz`: subject-disjoint training windows taken from official UCI train (used to fit the model and input norms).
- `validation.npz`: volunteers set aside from official UCI train (checkpoint selection, early stopping, Optuna).
- `test.npz`: official UCI test partition, converted to the same contract (final evaluation only).
- `split.json`: human-readable record of the split (seed, fraction, channel/class names, per-partition window counts, subject IDs, class counts).

## What the providers give us

For each window they ship inertial signals, an activity label, a subject ID, and the optional 561-feature vector described above. The useful part for us is the inertial time series: shape `(N, 128, 9)` after we stack the nine channels. Labels and subject IDs are aligned to those windows. Acceleration in the raw files is in g; gyroscope is in rad/s. The providers also separated gravity and body motion with a Butterworth filter before releasing the body acceleration channels.

## What we still do

From the repo root:

Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m src.prepare_data --data-dir data
```

macOS / Linux:

```bash
.venv/bin/python -m src.prepare_data --data-dir data
```

Defaults are seed 444, validation fraction 0.2, and output under `data/processed`.

In short:

1. Load the inertial channels in fixed order (`total_acc`, `body_acc`, `body_gyro`, each x/y/z) and convert acceleration from g to m/s². Gyroscope stays in rad/s.
2. Remap activity IDs from UCI `1..6` to zero-based `0..5`.
3. Split validation from the official training subjects by randomly assigning whole volunteers (seed 444), so no person appears in both train and validation. The official test set is left alone for final evaluation.
4. Refuse the split if any partition is missing an activity, or if official train and test subjects overlap.
5. Write the three NumPy archives (`train.npz`, `validation.npz`, `test.npz`) and `split.json`.

With the supplied data and defaults that lands at 5,667 training windows (16 subjects), 1,685 validation windows (5 subjects), and 2,947 official test windows (9 subjects). All three subject sets are disjoint.

Those `.npz` files stay in physical units. Preparation does not normalize channels or apply augmentation.

When training starts, per-channel mean and std are computed from `train.npz` only and saved in the checkpoint. Validation, test, and live inference all pass unnormalized windows through that same checkpoint scaling.

If augmentation is enabled, it is applied on the fly while reading training batches. The arrays stored in the `.npz` files are unchanged, and validation and prediction still see the original windows.

## Leakage rules we take into account

- Same person never appears in more than one of train, validation, or test.
- Training checks subject overlap again before fitting.
- Model selection and Optuna score validation only. Save the official test set for finalist models.
- Inference expects unnormalized SI windows. Do not convert units or normalize twice.
