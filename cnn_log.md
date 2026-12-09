# **Monday**, 11/9/2026

### *Cyril*

1. Set up the `.venv`, dependency list, `.gitignore`, and README setup instructions to make the project easier to reproduce on both teammates' computers.
2. Started EDA by loading the UCI HAR sensor files into data frames and plotting each channel against time for representative activities and subjects.
    - The dataset contains six activities and nine channels: total acceleration, body acceleration, and gyroscope readings, each with x, y, and z axes.
    - Each example contains **128 samples at 50 Hz**, representing approximately **2.56 seconds** of activity.
    - Used the official training partition for exploration: **7,352 windows from 21 subjects**. Kept the official test partition of **2,947 windows from nine other subjects** separate.
    - Began recording observations about stationary versus moving activities and how gravity affects total acceleration even when the person is not moving.
3. Began organizing the repository and adapting the `src/` scripts from our ocean-forecasting project.
    - Separated data loading, model definitions, training, evaluation, and prediction so the CNN and LSTM could share a pipeline.
    - This setup continued into November 10, when the imported source scripts and file-architecture changes were committed.


# **Wednesday**, 11/25/2026

### *Cyril*

1. Finished EDA comparing channel means, within-window variability, and correlations between sensor channels.
    - Lying down appeared particularly distinguishable using mean total acceleration along x. Across the official training partition, mean x acceleration was approximately **0.70 m/s² for lying down**, compared with **9.31–9.82 m/s²** for the other activities.
    - Stationary activities had much less within-window variation than moving activities. Median within-window standard deviation of total x acceleration was approximately **0.03–0.05 m/s²** for sitting, standing, and lying down, compared with **2.15–3.64 m/s²** for walking and stairs.
    - These values support the visual observations, but they do not establish that one channel alone can perfectly classify every example. Sitting and standing still overlap.
    - These numerical EDA summaries were calculated from the saved data while expanding this log on December 8; they quantify the earlier observations.
2. Adapted the training pipeline for six-class activity recognition and established a subject-disjoint validation split.
    - Training: **5,667 windows from 16 subjects**. Validation: **1,685 windows from five subjects**. The nine official test subjects remained reserved.
    - Used seed **444** and fitted channel normalization on training data only.
    - Converted acceleration from g to m/s² using **9.80665**; gyroscope readings remained in rad/s.
    - Replaced the forecasting objective with six-class classification and cross-entropy loss. Selected checkpoints using validation **macro F1**, with validation loss breaking ties.
3. Trained the initial small CNN and established a baseline for later changes.
    - Configuration: **32 hidden channels**, kernel size **5**, dropout **0.1**, batch size **64**, learning rate **0.001**, and weight decay **0.0001**.
    - Allowed up to **20 epochs**, with early-stopping patience of **5**. The best checkpoint was epoch **2**, and training stopped after epoch **7**.
    - Baseline validation accuracy: **95.79%**. Validation macro F1: **0.9584**.
    - The saved baseline confusion matrix correctly classified **307/307** lying-down windows. A major weakness was standing being classified as sitting: **55/301** standing windows.
    - The majority-class reference achieved **18.22% accuracy** and **0.0514 macro F1**, providing a simple comparison for the CNN.
    - Saved checkpoints, configurations, learning histories, and metrics so later runs could be compared against this baseline.


# **Friday**, 11/27/2026

### *Cyril*

1. Added the first level of training-data augmentation: random rotations of the y/z axes while keeping x unchanged.
    - Applied augmentation to approximately **50% of training windows**. Selected windows received a **90°, 180°, or 270°** rotation with equal probability.
    - Implemented the rotations using paired swaps and sign changes: `(x, -z, y)`, `(x, -y, -z)`, or `(x, z, -y)`. These are proper rotations; swapping y and z alone would produce a reflection.
    - Applied the same transformation to all **128 timesteps** and all three sensor groups, preserving vector magnitudes and activity labels.
    - Kept x fixed to preserve that axis's posture information. x is a phone axis and is not universally vertical, particularly when the person lies down.
    - The purpose was to expose the model to different sensor orientations around x. This does not reproduce every phone placement or every change in walking direction.
    - Applied transformations before normalization, on copies of training windows. Standard validation and test inputs stayed unchanged.
2. Trained the rotation-augmented CNN using the same architecture and training settings as the clean baseline.
    - Best checkpoint: epoch **7**. Training stopped after epoch **12**.
    - Clean-validation accuracy: **94.01%**, versus **95.79%** for the baseline, a decrease of **1.78 percentage points**.
    - Clean-validation macro F1: **0.9382**, versus **0.9584**, a decrease of **0.0202**.
    - Standing-to-sitting errors decreased from **55 to 26**, but downstairs-to-walking errors increased from **5 to 53**.
    - This showed a tradeoff rather than an overall clean-validation improvement. Better orientation robustness still needed a separate rotated-input comparison.
3. Checked that augmentation preserved shapes, labels, original arrays, and consistent sensor rotations. The augmentation and existing pipeline checks passed: **18 tests** at this stage.


# **Saturday**, 11/28/2026

### *Cyril*

1. Connected the trained CNN to live iPhone data using Sensor Logger and a Python HTTP receiver.
    - Collected acceleration, gravity, and gyroscope streams, aligned their timestamps, and assembled the model's **128 × 9** input windows. Total acceleration was reconstructed from body acceleration plus gravity.
    - The live stream reported approximately **50.1 Hz** for all three sensor streams, close to the **50 Hz** training-data rate.
    - A full window represented approximately **2.56 seconds**. With roughly one-second delivery batches, predictions began after about **3–4 seconds** and updated approximately once per second.
    - The first live output alternated between sitting and standing, with winning model scores around **0.49–0.55**. This identified a practical weakness, but these scores were not measured accuracy.
2. Began using live checks alongside validation results when comparing models.
    - Live checks helped reveal phone-placement and preprocessing differences that the original dataset might not expose.
    - Kept the official test set reserved for final evaluation. Repeatedly tuning against either a fixed test set or the same live routine can bias model selection, so live demonstrations alone do not prove that overfitting has been avoided.
    - No labeled live-test accuracy or macro F1 was saved at this stage; the phone checks were qualitative.
3. Added automated grid search with separate trial folders, checkpoints, saved configurations, and a leaderboard ranked by validation macro F1.
    - First compared learning rates **0.0001**, **0.0003**, and **0.001**, keeping rotation probability **0.5**, dropout **0.1**, batch size **64**, and seed **444** fixed.
    - Increased the sweep's maximum training budget to **50 epochs** with patience **10**, giving smaller learning rates more time to converge.
    - Learning rate **0.0001**: validation accuracy **92.82%**, macro F1 **0.9267**.
    - Learning rate **0.0003**: validation accuracy **95.79%**, macro F1 **0.9567**; best checkpoint at epoch **14**.
    - Learning rate **0.001**: validation accuracy **94.01%**, macro F1 **0.9382**.
    - The winning learning rate improved macro F1 by **0.0185** relative to the original rotation run, while retaining orientation augmentation. It remained slightly below the clean baseline's **0.9584**.
4. Expanded the search to learning rate, weight decay, hidden-channel count, and kernel size: **3 × 3 × 3 × 3 = 81 planned combinations**.
    - The first sweep continued past midnight into **November 29**; its saved results contain **42 completed trials**, not a completed 81-trial search.
    - Its best recorded configuration used learning rate **0.0003**, weight decay **0**, **16 hidden channels**, and kernel size **3**.
    - That configuration reached **95.79% validation accuracy** and **0.9579 macro F1**, with **2,214 parameters** versus **12,166** in the original CNN—approximately **81.8% fewer parameters**.
    - This was a promising smaller candidate. Validation ranking alone did not establish that it was the best live-phone model.


# **Monday**, 12/7/2026

### *Cyril*

1. Improved experiment tracking and reproducibility around the existing Optuna tuning workflow.
    - Added checks tying each saved study to its database, output folder, configuration, augmentation settings, search space, and training/validation data hashes.
    - Prevented existing trial folders from being overwritten and prevented changed experiments from being mixed into the same resumed study.
    - Updated setup documentation and ignore rules for local experiment artifacts. At this checkpoint, **all 50 tests passed**; this was before the later augmentation edits.
2. Extended the existing quarter-turn augmentation with **±10° angular jitter**.
    - Kept the **50%** augmentation probability. Selected windows now received a base rotation of **90°, 180°, or 270°**, plus one uniformly sampled offset between **−10° and +10°**.
    - This covered **80°–100°**, **170°–190°**, and **260°–280°**, rather than only exact quarter turns.
    - Used the standard rotation equations, `y' = cos(θ)y − sin(θ)z` and `z' = sin(θ)y + cos(θ)z`, with one angle shared across the whole window and all sensor groups.
    - Kept x, timing, labels, and vector magnitudes unchanged. Standing remained included because angular jitter changes sensor orientation without introducing extra motion.
3. Ran a matched control-versus-jitter comparison with macro F1 as the primary metric.
    - Both runs used **32 hidden channels**, kernel size **5**, dropout **0.1**, learning rate **0.0001**, weight decay **0.0001**, batch size **64**, seed **444**, a **20-epoch** limit, and patience **5**.
    - Used separate output folders. This fresh control was necessary because the older saved rotation run used learning rate **0.001**.
    - Control: **91.22% clean-validation accuracy**, **0.9102 macro F1**, best epoch **19**, training time **41.1 seconds**.
    - With jitter: **91.45% clean-validation accuracy**, **0.9128 macro F1**, best epoch **20**, training time **46.1 seconds**.
    - Jitter improved clean accuracy by **0.24 percentage points** and macro F1 by **0.0027**, with approximately **5 seconds** of additional training time in these runs.
4. Evaluated both checkpoints on the same validation data at **0°, 80°, 90°, 100°, 170°, 180°, 190°, 260°, 270°, and 280°**.
    - Mean macro F1 across the nine nonzero angles: **0.7554 control → 0.7540 jitter**.
    - Mean macro F1 across the six intermediate angles, excluding exact quarter turns: **0.7549 control → 0.7537 jitter**.
    - The small clean-data gain did not translate into an average rotated-input gain. This single-seed comparison did not establish a consistent benefit from jitter.
    - Both runs reached the **20-epoch limit** while loss was still falling. Proposed a matched follow-up with **50 epochs** and patience **10**; no completed follow-up results were found in the saved outputs when expanding this log.

### Gaussian noise augmentation experiment

- Added optional zero-mean Gaussian measurement noise during training.
- Noise is applied to 25% of windows, independently of orientation augmentation.
- Noise standard deviation is 0.5% of the corresponding original training-signal standard deviation.
- Acceleration noise is scaled using body-acceleration channels and shared between corresponding total/body channels, preserving their implied gravity difference.
- Gyroscope noise uses its own channel scales.
- Noise affects all three axes and is applied after rotation, before normalization.
- Noise is disabled by default; standard validation and inference remain unchanged.
- Compared matched control/noise runs with a maximum of 50 epochs and patience 10.
- Primary metric: macro F1.

Results:

- Regression tests: pending
- Control clean macro F1: pending
- Noise-model clean macro F1: pending
- Control noisy-input macro F1: pending
- Noise-model noisy-input macro F1: pending
- Standing/sitting F1 changes: pending
- Decision to retain noise: pending


# **Tuesday**, 12/9/2026

### *Cyril / shared*

1. Promoted the existing rotation-grid winner into live deployment as `models/live/cnn_rotation.pt` (2,214 parameters; recipe `configs/cnn/rotation_finalist.yaml`). Validation macro F1 for that checkpoint was **0.958**.
2. Merged CNN and LSTM into one live registry on `main` so the dashboard can switch models.
3. Ran official held-out test once on the promoted checkpoint (`data/processed/test.npz`):
   - Accuracy **0.897**
   - Macro F1 **0.896**
   - Per-class F1: Walking 0.926, upstairs 0.952, downstairs 0.907, Sitting 0.765, Standing 0.824, Lying 1.000
   - Sitting remains the weak class (many sitting windows predicted as standing).
   - Report path: `outputs/cnn_rotation_official_test/test_metrics.json` (local; not required in git).

**CNN finalist for the report/demo:** rotation-grid winner above. Noise/jitter experiments stay exploratory and were not promoted.


*Record basis: earlier project chats, Git history, the EDA notebook, and saved files under `outputs/`. Validation scores above are not live-phone accuracy. The 12/9 entry adds the official test numbers for the promoted live CNN.*
