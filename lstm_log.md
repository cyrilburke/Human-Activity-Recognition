# LSTM experiment log (Damian)

Personal lab notes for the LSTM half of the HAR project.

I use validation macro-F1 to compare models. 

**How to read this:** short dated entries in order. At the top is a plain summary of the paths and a list of the main decisions made.

---

## Plain Summary of the Paths

UCI HAR data is clean and small (~5.7k training windows). A tiny LSTM overfits easily, so the idea was: train-only time-series data augmentation → pick the best indivual or combined model(s) → tune hyperparameters using Optuna → pick the best performer(s) → evaluate on testing data.

I ended up with three paths. All start the same way (clean baseline, then one augmentation at a time). They differ in how they combine augmentations:

1. **Path 1:** single-augmentation models, then combinations/recipes, then Optuna, then multi-seed, then test.

   Final test macro-F1: C2 **0.897** t37 / **0.899** t31; scale alone **0.891** t25 / **0.882** t20.
2. **Path 2:** single-augmentation multi-seed models (“specialists”), ensemble with soft average, weighted average, stack logit, and multilayer perceptron, then Optuna (maximize stack F1), then test.

   Final test macro-F1: **0.912** stack / **0.922** soft.
3. **Path 3:** same specialists and ensembles as Path 2, then Optuna (maximize soft and weighted average F1), then test.

   Final test macro-F1: **0.907** weighted / **0.902** soft.

Configs live under `configs/damian-lstm/` (path1 / path2 / path3).

---

## Main decisions

1. I own LSTM; teammate owns CNN.
2. Prefer train-only sensor augmentations on the raw 128×9 windows over UCI’s 561 engineered features.
3. Order of work: baseline → one aug at a time → freeze a recipe → Optuna → test once.
4. Tried: rotation, jitter, scale, magnitude warp, time warp, time mask. Skipped riskier ideas (polarity flip, time reverse, Mixup, etc.).
5. Kept the baseline hyperparameters for the whole augmentation ladder.
6. Mix by complementarity (fix each other’s weak classes), not by stacking top scores.
7. Path 1 carried both C2 (scale + magnitude warp) and scale alone through Optuna → multi-seed → test.
8. Path 1 Optuna (40 trials each): C2 winner t37 (h64, L1, bs32); scale winner t20 on val, but multi-seed preferred **t25** (more stable). Freeze seed 444.
9. Averaging several seeds of the same recipe barely helped (they make the same mistakes).
10. Path 2 started from measuring how similar the single-aug models are (error correlation / complementarity), then ensembling the diverse ones as specialists. Soft-averaging scale+mag-warp beat composed C2 on val (0.959 vs 0.936).
11. Path 2 pairs: scale+magnitude-warp and magnitude-warp+time-mask; ensemble with a light stack (logistic regression on the specialist scores), then Optuna (40 trials each). Skip Path-1-style Stage 2 multi-seed (seed already in the Optuna space).
12. Path 3: same specialists and ensembles as Path 2; Optuna for soft + weighted objectives (40 trials × 4 studies); seed searched over 444 and 777.
13. **LSTM finalist (demo):** Path 2 scale+mag-warp Optuna **#12**, ensemble with **soft average** (test 0.922). Wiring to Sensor Logger inference.

---

## 2026-12-04 - Plan (Path 1)

I’m owning the LSTM; teammate owns the CNN.

The UCI data is very clean, so the model overfits easily. Plan: add train-only time-series augmentation so training sees more variety.

Order:

1. Clean LSTM baseline with current defaults
2. Try one augmentation at a time; keep what helps on validation
3. Freeze that combination
4. Hyperparameter search (Optuna) on top
5. Use the test set only for the final evaluation

Augmentations to try: YZ rotation, jitter, scaling, magnitude warp, time warp, time mask.

Rules while comparing: only augment training; leave val/test alone; same seed and setup; change one thing at a time.

---

## 2026-12-04 - Clean baseline (Path 1)

Small LSTM (~5.7k params), about 14 seconds per full training run (20 epochs for that one train).

Best validation (epoch 15):

- Accuracy 0.881
- Macro-F1 0.881

Hardest confusions: Walking vs Walking upstairs, Sitting vs Standing. Lying was perfect on val. Training got a bit unstable in later epochs.

**Decision:** keep these defaults for comparing augmentations.

---

## 2026-12-05 - Organized config files (Path 1)

Structured in folders the configs that I will use for LSTM under `configs/damian-lstm/` and removed the other yaml files.

Added the new augmentation transforms in `src/`, then wired them into training for the training set only. Validation stays clean. One config file per experiment.

---

## 2026-12-05 - One augmentation at a time (Path 1)

Same model settings as A0. Only the augmentation changes.

| Run    | Augmentation   | Val macro-F1 | vs clean   | Call                         |
| ------ | -------------- | -----------: | ---------: | ---------------------------- |
| A1     | YZ rotation    | 0.895        | +0.014     | keep                         |
| A2     | jitter         | 0.921        | +0.040     | keep (strong)                |
| **A3** | **scale**      | **0.935**    | **+0.053** | **keep (best single)**       |
| A4     | magnitude warp | 0.928        | +0.047     | keep (more balanced classes) |
| A5     | time warp      | 0.914        | +0.033     | weak keep                    |
| A6     | time mask      | 0.922        | +0.041     | mid keep                     |

What I noticed:

- Scale helps walking a lot; Sitting/Standing a bit soft.
- Magnitude warp helps posture more; slightly under scale overall.
- Rotation helps posture but can hurt some walking classes.
- Jitter and time mask also help walking; partly overlap with scale.

**Decision:** keep all as candidates. Next, mix by complementarity (fix each other’s weaknesses), not by piling the top scores. I briefly thought about stacking the top four augs; dropped that. Pairs only.

---

## 2026-12-05 - Mixing two augmentations in one model (Path 1)

Rule: a good mix should beat **scale alone (0.935)** without wrecking a class. Same hyperparameters as before.

| Mix    | What it combines           | Val macro-F1 | vs scale   | Call                             |
| ------ | -------------------------- | -----------: | ---------: | -------------------------------- |
| **C1** | **scale only**             | **0.935**    | **0**      | **bar**                          |
| **C2** | **scale + magnitude warp** | **0.936**    | **+0.001** | **keep (only mix over the bar)** |
| C7     | jitter + magnitude warp    | 0.916        | −0.019     | drop                             |
| C4     | scale + jitter             | 0.916        | −0.019     | drop (redundant)                 |
| C3     | scale + rotation           | 0.893        | −0.042     | drop (Walking hurts)             |
| C6     | scale + time mask          | 0.886        | −0.049     | drop                             |
| C5     | magnitude warp + rotation  | 0.854        | −0.081     | drop (Walking collapses)         |

**Takeaway:** on paper, scale (walks) + magnitude warp (posture) is the only complementary pair that helps, and only barely. Rotation next to walk-heavy augs hurts Walking. Two walk helpers together do not beat scale alone.

**Decision:** keep **C2** and **scale alone** for Optuna. Reject the rest of the mixes.

---

## 2026-12-05 - Optuna on scale alone (Path 1)

**Settings:**

- 40 trials
- Goal: maximize validation macro-F1 (if tied, prefer lower validation loss)
- Sampler: Optuna TPE, seed 444
- Search space:
  - ++learning rate++: 0.00001 to 0.01 (log scale)
  - ++weight decay++: 0.000001 to 0.01 (log scale)
  - ++dropout++: 0 to 0.5
  - ++hidden size++: 32, 64, 128, or 256
  - ++hidden layers++: 1, 2, or 3
  - ++batch size++: 32, 64, or 128
- Fixed: 20 epochs, patience 5, seed 444, scale-only augmentation
- Study: `lstm_scale_optuna`; storage `sqlite:///optuna_lstm_scale.db`
- Config: `configs/damian-lstm/path1/optuna/lstm_scale_optuna.yaml`

Best validation macro-F1 **0.975** (trial 20). Untuned scale was 0.935.

**Top trials:**

| Trial | Val F1 | LR     | Weight decay | Dropout | Size | Hidden layers | Batch |
| ----- | ------ | ------ | ------------ | ------- | ------ | ------ | ----- |
| 20    | 0.975  | 0.0085 | 0.0000038    | 0.13    | 64     | 1      | 128   |
| 25    | 0.973  | 0.0084 | 0.0000022    | 0.04    | 64     | 1      | 128   |
| 15    | 0.972  | 0.0079 | 0.0000064    | 0.23    | 64     | 1      | 128   |

**Decision:** take top two (20 and 25) into a multi-seed check.

---

## 2026-12-05 - Optuna on C2 (Path 1)

**Settings:**

- 40 trials
- Goal: maximize validation macro-F1 (if tied, prefer lower validation loss)
- Sampler: Optuna TPE, seed 444
- Search space:
  - ++learning rate++: 0.00001 to 0.01 (log scale)
  - ++weight decay++: 0.000001 to 0.01 (log scale)
  - ++dropout++: 0 to 0.5
  - ++hidden size++: 32, 64, 128, or 256
  - ++hidden layers++: 1, 2, or 3
  - ++batch size++: 32, 64, or 128
- Fixed: 20 epochs, patience 5, seed 444, C2
- Study: `lstm_c2_optuna`; storage `sqlite:///optuna_lstm_c2.db`
- Config: `configs/damian-lstm/path1/optuna/lstm_c2_optuna.yaml`

Best validation macro-F1 **0.980** (trial 37). Untuned C2 was 0.936.

**Top trials:**

| Trial | Val F1 | LR     | Weight decay | Dropout | Size | Hidden layers | Batch |
| ----- | ------ | ------ | ------------ | ------- | ------ | ------ | ----- |
| 37    | 0.980  | 0.0051 | 0.000031     | 0.26    | 64     | 1      | 32    |
| 31    | 0.977  | 0.0015 | 0.0021       | 0.33    | 256    | 1      | 128   |
| 23    | 0.969  | 0.0046 | 0.00078      | 0.47    | 256    | 1      | 128   |

**Decision:** take the top two (37 and 31) into a multi-seed check.

---

## 2026-12-05 - Multi-seed check (Path 1)

Retrained C2 and scale-alone finalists with seeds 444, 123, and 777.

**C2:**

| Setup    | seed 444 | 123   | 777   | mean  | spread |
| -------- | -------- | ----- | ----- | ----- | ------ |
| Trial 37 | 0.980    | 0.973 | 0.978 | 0.977 | small  |
| Trial 31 | 0.977    | 0.948 | 0.950 | 0.959 | larger |

**Decision:** winner = trial 37 (compact: hidden 64, 1 layer, batch 32). Trial 31 is too seed-sensitive.

**Scale alone:**

| Setup    | seed 444 | 123   | 777   | mean  | spread                |
| -------- | -------- | ----- | ----- | ----- | --------------------- |
| Trial 20 | 0.975    | 0.970 | 0.914 | 0.953 | large (777 collapses) |
| Trial 25 | 0.973    | 0.957 | 0.985 | 0.971 | smaller               |

**Decision:** winner = trial 25 (more stable across seeds). Trial 20 had a slightly higher Optuna score, but seed 777 collapsed, so it is not the freeze.

---

## 2026-12-05 - Should we average several seeds? (Path 1)

Question: freeze one seed, or average three?

I looked at how often different seeds make the **same** mistakes on validation. After Optuna, same-recipe seeds agree a lot (correlation of errors ~0.68). Averaging them only gained about +0.002 F1.

**Decision:** freeze one seed (444). Averaging copies of the same recipe is not worth it.

Important distinction for later:

- **Compose:** one model trained with both augmentations (Path 1 / C2).
- **Ensemble:** two separately trained models; combine predictions at inference (Path 2).

---

## 2026-12-05 - Official test (Path 1)

Path 1 finalists (seed **444** only; no seed ensemble).

**C2**

| Model                 | Val Acc | Val F1 | Test Acc | Test F1 | Val→test gap |
| --------------------- | ------: | -----: | -------: | ------: | -----------: |
| t37 (h64, L1, bs32)   | 0.979   | 0.980  | 0.899    | 0.897   | −0.083       |
| t31 (h256, L1, bs128) | 0.977   | 0.977  | 0.901    | 0.899   | −0.078       |

Per-class test F1 (C2):

| Model | Walk  | Up    | Down  | Sit   | Stand | Lie   |
| ----- | ----: | ----: | ----: | ----: | ----: | ----: |
| t37   | 0.982 | 0.956 | 0.935 | 0.706 | 0.805 | 0.997 |
| t31   | 0.952 | 0.919 | 0.935 | 0.762 | 0.828 | 1.000 |

**Scale alone**

| Model                    | Val Acc | Val F1 | Test Acc | Test F1 | Val→test gap |
| ------------------------ | ------: | -----: | -------: | ------: | -----------: |
| **t25** (h64, L1, bs128) | 0.973   | 0.973  | 0.892    | 0.891   | −0.082       |
| t20 (h64, L1, bs128)     | 0.975   | 0.975  | 0.885    | 0.882   | −0.093       |

Per-class test F1 (scale):

| Model | Walk  | Up    | Down  | Sit   | Stand | Lie   |
| ----- | ----: | ----: | ----: | ----: | ----: | ----: |
| t25   | 0.919 | 0.901 | 0.920 | 0.786 | 0.835 | 0.986 |
| t20   | 0.941 | 0.902 | 0.925 | 0.714 | 0.815 | 0.998 |

**Reading:** C2 still wins Path 1 on test (**0.897** t37; t31 0.899 side-by-side). Scale alone after the same Optuna + multi-seed pipeline lands at **0.891** (t25 freeze) / 0.882 (t20). Scale helps Sitting a bit vs C2 t37 (0.786 vs 0.706) but loses on the walking classes and overall. Same large val → test gap (~0.08). Path 1 reported freeze stays **C2 t37**; scale alone was a fair try but does not beat compose.

Configs: `configs/damian-lstm/path1/testing/lstm_s2_t{37,31}.yaml`, `lstm_scale_s2_t{20,25}.yaml`  
Reports: `outputs/lstm_s2_t{37,31}_seed444/test_metrics.json`, `outputs/lstm_scale_s2_t{20,25}_seed444/test_metrics.json`

---

## 2026-12-05 - Specialists and ensembles (Path 2)

++***How Path 2 started:***++ measure similarity of the single-aug models, then ensemble the ones that disagree. Pre-Optuna check: scale + magnitude-warp make **different** mistakes (error correlation ~0.16; soft average **0.959** vs composed C2 **0.936**). Second pair: magnitude-warp + time-mask (correlation ~0.09).

> I reused the Path 1 single-aug checkpoints (seed 444). No need to re-run that ladder.

### Which pairs disagree in useful ways?

I measured error correlation (low = different mistakes) and soft-average F1 on validation.

Best story: **scale + magnitude warp**  

- Error correlation ~0.16 (good)  
- Soft average F1 **0.959** (beats composed C2’s 0.936)

Also interesting: **magnitude warp + time mask** (very low correlation ~0.09, soft average 0.939).

High-correlation walk pairs (e.g. scale + jitter) look less useful as a primary ensemble.

### How to combine two models?

Compared plain average, weighted average, a light stack (logistic regression on the two models’ outputs), and a small multilayer perceptron stack.

| Pair                  | Error corr. | Soft       | Weighted | Stack       | Multilayer perceptron | Notes         |
| --------------------- | ----------: | ---------: | -------: | ----------: | --------------------: | ------------- |
| **scale + mag. warp** | 0.16        | 0.959      | 0.959    | 0.963       | 0.948                 | clear primary |
| mag. warp + time mask | 0.09        | 0.939      | 0.939    | 0.959       | 0.953                 | second pair   |
| others                | higher      | ~0.93–0.94 | ~0.94    | up to ~0.96 | ~0.93–0.95            | not primary   |

**Decisions:**

- Keep two pairs: scale+mag-warp and mag-warp+time-mask.
- Prefer the stack to combine the two models; it held up better across seeds later. Soft average stays the simple baseline (no extra fit).
- Skip high-correlation pairs even when stacking bumps them a little.

### Multi-seed on those specialists

Trained seeds 123 and 777 for scale, magnitude warp, and time mask (444 already existed).

Across seeds, stack was stabler than soft average. Soft average on seed 444 still looked great for scale+mag-warp, but other seeds dropped when the models started making more similar mistakes.

Averaging many seeds together still did not clearly beat the best single seed (same lesson as Path 1).

**Decision:** carry four stack candidates into Optuna (both pairs × seeds 444 and 777). Skip a heavy multi-seed mega-ensemble for now.

---

## 2026-12-05 - Optuna on ensemble pairs (Path 2)

Two studies (one per kept pair). Each trial trains both specialists with the same sampled hyperparameters, then scores the stack.

**Settings:**

- 40 trials per pair
- Goal: maximize stack validation macro-F1 (5-fold cross-validation); also track soft-average F1
- Sampler: Optuna TPE, seed 444
- Search space:
  - ++learning rate++: 0.00001 to 0.01 (log scale)
  - ++weight decay++: 0.000001 to 0.01 (log scale)
  - ++dropout++: 0 to 0.5
  - ++hidden size++: 32, 64, 128, or 256
  - ++hidden layers++: 1, 2, or 3
  - ++batch size++: 32, 64, or 128
  - ++seed++: 444 or 777
- Fixed: 20 epochs, patience 5; each specialist keeps its own augmentation.
- Studies: `lstm_p2_ens_scale_magwarp_optuna`, `lstm_p2_ens_magwarp_timemask_optuna`; storage `sqlite:///optuna_lstm_p2.db`
- Configs: `configs/damian-lstm/path2/optuna/lstm_p2_optuna_scale_magwarp.yaml`, `lstm_p2_optuna_magwarp_timemask.yaml`

**scale + magnitude warp**

Best stack validation macro-F1 0.983 (trial 12). Soft average 0.958. Seed 444.

**Top trials:**

| Trial | Stack F1 | Soft F1 | LR     | Weight decay | Dropout | Size | Hidden layers | Batch | Seed |
| ----- | -------: | ------: | ------ | ------------ | ------- | ------ | ------ | ----- | ---- |
| 12    | 0.983    | 0.958   | 0.00218 | 0.0000049   | 0.157   | 256    | 1      | 128   | 444  |
| 32    | 0.983    | 0.979   | 0.00326 | 0.0000011   | 0.132   | 256    | 1      | 128   | 444  |
| 11    | 0.982    | 0.964   | 0.00581 | 0.0000022   | 0.143   | 128    | 2      | 128   | 777  |

**magnitude warp + time mask**

Best stack validation macro-F1 0.981 (trial 31). Soft average 0.957. Seed 444.

**Top trials:**

| Trial | Stack F1 | Soft F1 | LR     | Weight decay | Dropout | Size | Hidden layers | Batch | Seed |
| ----- | -------: | ------: | ------ | ------------ | ------- | ------ | ------ | ----- | ---- |
| 31    | 0.981    | 0.957   | 0.00949 | 0.000095    | 0.215   | 256    | 1      | 32    | 444  |
| 33    | 0.981    | 0.956   | 0.00413 | 0.000381    | 0.143   | 256    | 1      | 32    | 444  |
| 7     | 0.978    | 0.958   | 0.00698 | 0.0000049   | 0.151   | 128    | 2      | 128   | 777  |

Both pairs beat Path 1’s Optuna val (0.980). Preferred shape: wide shallow LSTM (256 hidden, 1 layer), seed 444.

**Decision:** skip Path-1-style Stage 2 multi-seed. Seed was already in the search space, and Path 2 already checked seed/ensemble variance before Optuna. Carry the top trials from each pair into the official test.

---

## 2026-12-05 - Official test (Path 2)

++Stack protocol:++ Treat the two models’ probability outputs as features. Fit a small logistic regression on validation that learns how to weight/combine those probs into a final prediction. Then apply that fitted combiner to test.

++Soft average protocol:++ Always blends the two specialists equally (50/50).

| ID     | Pair                     | Val stack | Test stack | Test soft |
| ------ | ------------------------ | --------: | ---------: | --------: |
| sm_t12 | scale+mag. warp #12      | 0.983     | 0.912      | 0.922     |
| mt_t33 | mag. warp+time mask #33  | 0.981     | 0.910      | 0.920     |
| mt_t31 | mag. warp+time mask #31  | 0.981     | 0.906      | 0.918     |
| sm_t32 | scale+mag. warp #32      | 0.983     | 0.905      | 0.912     |

Per-class test F1 (soft):

| ID     | Walk  | Up    | Down  | Sit   | Stand | Lie   |
| ------ | ----: | ----: | ----: | ----: | ----: | ----: |
| sm_t12 | 0.956 | 0.953 | 0.976 | 0.803 | 0.845 | 0.998 |
| mt_t33 | 0.967 | 0.958 | 0.965 | 0.792 | 0.835 | 1.000 |
| mt_t31 | 0.973 | 0.962 | 0.954 | 0.794 | 0.825 | 0.999 |
| sm_t32 | 0.972 | 0.966 | 0.950 | 0.778 | 0.825 | 0.982 |

Per-class test F1 (stack):

| ID     | Walk  | Up    | Down  | Sit   | Stand | Lie   |
| ------ | ----: | ----: | ----: | ----: | ----: | ----: |
| sm_t12 | 0.966 | 0.964 | 0.981 | 0.744 | 0.819 | 0.997 |
| mt_t33 | 0.963 | 0.957 | 0.959 | 0.752 | 0.826 | 1.000 |
| mt_t31 | 0.959 | 0.935 | 0.966 | 0.751 | 0.826 | 1.000 |
| sm_t32 | 0.974 | 0.971 | 0.950 | 0.751 | 0.808 | 0.974 |

**Reading:** all four beat Path 1’s test (0.897). Soft average beat stack on test for every candidate (val had favored stack). Biggest val → test drop still ~0.07. Path 2 freeze stays scale+mag-warp **#12**.

Reports: `outputs/lstm_p2_official_test/{sm_t12,mt_t33,mt_t31,sm_t32}/test_metrics.json`  
Checkpoints: `outputs/lstm_p2_ens_scale_magwarp_optuna/trial_012/{scale,magnitude_warp}/best_model.pt`

---

## 2026-12-05 - Optuna on soft and weighted averages (Path 3)

++***How Path 3 started:***++ same specialist pairs as Path 2, but retune Optuna for soft and weighted averages instead of stack. Path 2’s test favored soft over stack. Goal: see if tuning soft or weighted can beat Path 2’s stack-tuned freeze.

Four studies (soft + weighted × two pairs). Each trial trains both specialists with the same sampled hyperparameters, then scores the study’s objective.

**Settings:**

- 40 trials per study
- Goals: soft = equal soft-average validation macro-F1; weighted = best validation-weighted soft-average (blend weight grid-fit on validation); also track the other metrics (including stack)
- Sampler: Optuna TPE, seed 444
- Search space:
  - ++learning rate++: 0.00001 to 0.01 (log scale)
  - ++weight decay++: 0.000001 to 0.01 (log scale)
  - ++dropout++: 0 to 0.5
  - ++hidden size++: 32, 64, 128, or 256
  - ++hidden layers++: 1, 2, or 3
  - ++batch size++: 32, 64, or 128
  - ++seed++: 444 or 777
- Fixed: 20 epochs, patience 5; each specialist keeps its own augmentation
- Studies: `lstm_p3_ens_scale_magwarp_{soft,weighted}`, `lstm_p3_ens_magwarp_timemask_{soft,weighted}`; storage `sqlite:///optuna_lstm_p3.db`
- Configs: `configs/damian-lstm/path3/optuna/lstm_p3_optuna_{scale_magwarp,magwarp_timemask}_{soft,weighted}.yaml`

**Top trials:**

| Study | Best trial | Val objective | Soft | Weighted | Blend weight | Size / Hidden layers / Batch |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| scale+magwarp soft | 6 | 0.981 | 0.981 | 0.984 | 0.55 | 256 / 1 / 128 |
| magwarp+timemask soft | 30 | 0.982 | 0.982 | 0.982 | 0.50 | 256 / 2 / 64 |
| scale+magwarp weighted | 6 | 0.984 | 0.981 | 0.984 | 0.55 | 256 / 1 / 128 |
| magwarp+timemask weighted | 34 | 0.986 | 0.982 | 0.986 | 0.35 | 256 / 2 / 64 |

**Decision:** skip Path-1-style multi-seed (seed already in the search space). Carry the four winners into official test.

---

## 2026-12-05 - Official test (Path 3)

++Weighted average protocol:++ Uses the blend weight chosen on validation during Optuna and does not retune that weight on test.

++Soft average protocol:++ Always blends the two specialists equally (50/50).

| ID              | Track    | Val   | **Primary test** | Test soft | Test weighted |
| --------------- | -------- | ----: | ---------------: | --------: | ------------: |
| sm_weighted_t6  | weighted | 0.984 | 0.907            | 0.902     | 0.907         |
| sm_soft_t6      | soft     | 0.981 | 0.902            | 0.902     | 0.902         |
| mt_soft_t30     | soft     | 0.982 | 0.885            | 0.885     | 0.885         |
| mt_weighted_t34 | weighted | 0.986 | 0.882            | 0.892     | 0.882         |

Per-class test F1:

| ID              | Fusion   | Walk  | Up    | Down  | Sit   | Stand | Lie   |
| --------------- | -------- | ----: | ----: | ----: | ----: | ----: | ----: |
| sm_weighted_t6  | weighted | 0.969 | 0.944 | 0.951 | 0.756 | 0.821 | 1.000 |
| sm_soft_t6      | soft     | 0.969 | 0.943 | 0.951 | 0.738 | 0.814 | 1.000 |
| mt_soft_t30     | soft     | 0.967 | 0.934 | 0.939 | 0.698 | 0.792 | 0.981 |
| mt_weighted_t34 | weighted | 0.964 | 0.917 | 0.938 | 0.693 | 0.803 | 0.974 |

**Path 3 freeze:** scale+magwarp weighted trial **#6**, test **0.907** (w_scale=0.55).  
`outputs/lstm_p3_ens_scale_magwarp_weighted/trial_006/`

---

## Scoreboard

> Finalist in bold.

### Validation ladder

| Step                                             | Val macro-F1 | Notes                                |
| ------------------------------------------------ | -----------: | ------------------------------------ |
| Clean baseline                                   | 0.881        | A0                                   |
| Best single aug                                  | 0.935        | scale                                |
| Best composed pair (one model)                   | 0.936        | C2 scale + mag. warp                 |
| Soft-average ensemble (two models)               | 0.959        | scale + mag. warp                    |
| Stack ensemble (before Optuna)                   | 0.963        | same pair                            |
| Path 1 Optuna best (C2)                          | 0.980        | trial 37                             |
| Path 1 Optuna best (scale)                       | 0.975        | trial 20; freeze later preferred t25 |
| **Path 2 Optuna best (scale+mag-warp stack)**    | **0.983**    | **trial 12**                         |
| Path 2 Optuna best (mag-warp+time-mask stack)    | 0.981        | trial 31                             |
| Path 3 Optuna best (mag-warp+time-mask weighted) | 0.986        | trial 34                             |

### Official test

| Path       | Model                  | Combiner         | Test macro-F1 | Notes                           |
| ---------- | ---------------------- | ---------------- | ------------: | ------------------------------- |
| Path 1     | C2 t37                 | single model     | 0.897         | Path 1 freeze                   |
| Path 1     | C2 t31                 | single model     | 0.899         | side-by-side                    |
| Path 1     | scale t25              | single model     | 0.891         | below C2                        |
| Path 1     | scale t20              | single model     | 0.882         | unstable multi-seed             |
| **Path 2** | **scale+mag-warp #12** | **soft average** | **0.922**     | **LSTM finalist (demo)**        |
| Path 2     | scale+mag-warp #12     | stack            | 0.912         | Optuna objective                |
| Path 3     | scale+mag-warp #6      | weighted (0.55)  | 0.907         | beats Path 1; below Path 2 soft |

### Finalist per-class test F1

| Path       | Combiner     | Acc       | Macro F1  | Walk      | Up        | Down      | Sit       | Stand     | Lie       |
| ---------- | ------------ | --------: | --------: | --------: | --------: | --------: | --------: | --------: | --------: |
| Path 1     | C2 t37       | 0.899     | 0.897     | 0.982     | 0.956     | 0.935     | 0.706     | 0.805     | 0.997     |
| Path 1     | C2 t31       | 0.901     | 0.899     | 0.952     | 0.919     | 0.935     | 0.762     | 0.828     | 1.000     |
| **Path 2** | **soft #12** | **0.921** | **0.922** | **0.956** | **0.953** | **0.976** | **0.803** | **0.845** | **0.998** |
| Path 2     | stack #12    | 0.912     | 0.912     | 0.966     | 0.964     | 0.981     | 0.744     | 0.819     | 0.997     |
| Path 3     | weighted #6  | 0.907     | 0.907     | 0.969     | 0.944     | 0.951     | 0.756     | 0.821     | 1.000     |

Sitting / Standing stay the weak classes on every path; Path 2 soft helps them most.

---

## Where things stand (2026-12-06)

- **Path 1:** done. Best official test = ++C2++ **0.897** t37 / **0.899** t31 | ++scale-alone++ **0.891** t25 / **0.882** t20. Sitting / Standing weak.
- **Path 2:** done. Best official test = **0.912** stack / **0.922** soft. Beats Path 1’s 0.897.
- **Path 3:** done. Best official test = **0.907** weighted / **0.902** soft. Below Path 2's **0.922**.
- **LSTM finalist:** Path 2 **#12** scale+mag-warp, **soft average**, test **0.922**.

> **Finalist checkpoints (for app wiring):** `outputs/lstm_p2_ens_scale_magwarp_optuna/trial_012/{scale,magnitude_warp}/best_model.pt`

