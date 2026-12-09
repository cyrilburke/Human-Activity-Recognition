# Live demo log (Damian)

Implementation diary for the Sensor Logger live app.

**How to read this:** short dated entries in order, oldest first. At the top is a plain summary of the live pipeline and the main decisions.

---

## Plain Summary of the Live Pipeline

Default live model is still a soft average of two LSTM specialists (scale and magnitude warp, Optuna trial 012, official test macro-F1 0.922). The dashboard can also switch to the rotation-grid CNN (`models/live/cnn_rotation.pt`, official test macro-F1 0.896). Registry: `configs/live/models.yaml`.

The active model answers "what does this 2.56 s window look like?". The app then decides "what should the screen say now?" with these steps:

1. **Axis remap** for the belt mount, before the model.
2. **Calibrate while standing**: a one-tap correction for the belt angle.
3. **Score every 0.5 s** on the newest 128-sample window.
4. **Majority vote** over the last 4 windows (2 s). Votes are counted, not averaged.
5. **1 s hold time**: a new label must win two updates in a row.
6. **Phone at rest**: a flat, almost motionless phone shows "Phone at rest" instead of Lying down.
7. **Position check**: OK, upside down, on its end, flat, or tilted, each with a fix.

The screen shows the label, "N of the last 4 windows agree", a 20-second strip, and the newest window's raw scores as bars.

---

## Main decisions

1. LSTM path at runtime is soft-average only: two specialists, equal weights, argmax. No stacker or blend search at runtime.
2. The dashboard can switch between LSTM (default) and CNN via `configs/live/models.yaml` / `src/live_models.py`.
3. Post-processing is added around the model without retraining.
4. A fixed remap handles the belt mount, and a one-tap calibration handles the rest.
5. Deploys restart the server, so the hosted site is never deployed during a live demo.

---

## 2026-12-06 - Plan locked

- Live model: Path 2 soft average, scale + magnitude warp trial 012.
- Dashboard: LSTM active, CNN disabled.

## 2026-12-06 - Soft-average wired

- `LiveServer` averages the two specialists' probabilities.
- `/api/status` exposes `available_models` and `active_model_id`. `POST /api/model` rejects CNN.
- `--checkpoint` is for debugging only.
- Unit tests cover soft averaging and the model API.

## 2026-12-06 - First smoke: stuck on Lying down

Live, the model said Lying down at over 95% most of the time, about 75% when moving.

- The stream was physically sane: |g| about 9.8 m/s², about 50 Hz.
- Gravity was mostly on Z. The phone was lying flat, screen out, so gravity ran through the screen.

**Decision:** The problem was the phone's orientation, not a broken model output. Waist placement alone was not the cause, so I had to work out the correct orientation by trial before anything else.

## 2026-12-06 - Remounted: better

- Upright on the belt, screen out: sit/stand flipped about half the time (expected for this pair), walking mostly right, lying above 95% when it fired.
- A phone flat on a desk still scores Lying down at about 99%. That case is handled by the rest check.

## 2026-12-06 - Smoothing, rest check, mount check

Added post-processing without retraining:

- Predictions every 25 samples (0.5 s at 50 Hz).
- Majority vote over 2 s. Votes are counted, not averaged, so one confident Lying down cannot outweigh three moderate windows.
- 1 s hold time for every label, Lying down included.
- Phone-at-rest check, two tests: whole window nearly motionless, or newest 1 s nearly motionless.
- Position check and the "N of the last 4 windows agree" wording, replacing the softmax percentage.

## 2026-12-06 - Standing read as Sitting: axis remap and calibration

**Cause:** the UCI phone was worn on the side of the waist. Mine is on the front of the belt. The hip tilt that separates sitting from standing lands on an axis the model ignores.

| UCI test windows, soft-average recall | Walking | Upstairs | Downstairs | Sitting | Standing | Lying |
|---|---|---|---|---|---|---|
| As recorded | 0.94 | 0.97 | 0.99 | 0.75 | 0.89 | 1.00 |
| Belt-mount axes, no remap | 0.44 | 0.58 | 0.87 | 0.22 | 0.54 | 1.00 |
| Belt-mount axes, with remap | 0.94 | 0.97 | 0.99 | 0.75 | 0.89 | 1.00 |

In the no-remap row, 45% of standing windows read as Sitting, which is what I saw live.

**Decisions:**

- **Remap:** model x = phone x, model y = phone z, model z = minus phone y. The screen should face forward. Turns of 15 to 30 degrees cost little (overall 0.909 and 0.898). At 45 degrees standing falls to 0.79 and sitting to 0.60. At 90 degrees it fails like no remap.
- **Calibrate while standing** (`POST /api/calibrate`): the app adds the rotation that matches your standing gravity to the UCI standing average. It refuses while moving (body motion above 0.5 m/s²) or when position is not OK.
- Rest check gained a 1 s fast path, so a desk phone shows Phone at rest about 1 s after it is put down, with no Lying down flash.
- Debug windows are saved every 5 s to `outputs/live_debug/`. 70 tests pass.

## 2026-12-06 - Setup flow and dashboard

- Setup page comes first, then the live view page. Back to live view turns green and pulses while the phone streams.
- Phone runs Sensor Logger; laptop runs the server and shows the labels.
- Setup shows the laptop's Wi-Fi address and a copyable phone page URL.
- Phone setup is one pass: Logger toggles, then Settings (HTTP Push, Standardise, 50 Hz), then start recording.
- Dashboard cleanup: removed duplicate headings, extra status badges, the buffer bar, and the Hz tiles.
- Mount picture (`phone-mount.svg`) shows the back of the phone as worn; the text beside it gives the belt placement.

## 2026-12-06 - Hosted at [motion-lab.fly.dev](http://motion-lab.fly.dev) (fly.io)

- Each visitor gets a private room with an 8-character code, its own live page, and its own push URL.
- Five rooms can be in use at once. A room holds a slot while its phone streams or its page checks in (within 2 minutes). It ends after 30 idle minutes.
- Same model, read from tracked copies in `models/live/` (listed in `configs/live/models.yaml`).
- Hosting: Fly.io, one `shared-cpu-1x` machine with 512 MB in `iad`. Container `python:3.12-slim` with CPU-only PyTorch (image about 257 MB, about 220 MB in use).
- Deploy bug: the server crashed on start because the soft average imported the offline evaluation code, which needs scikit-learn. The container doesn't install scikit-learn.
- Fix: the soft average is now plain numpy (mean of the two probability vectors, then argmax). Same predictions, no scikit-learn import.
- A test hides the training-only packages (scikit-learn, pandas, wandb) and runs the live averaging. If the live code imports one of them again, the test fails on my machine before the next deploy.
- **Deploying restarts the machine and ends every room.**

## 2026-12-06 - Hosted follow-ups

- QR code in setup step 3 (drawn with `segno`) opens the same room on the phone, so the push URL can be copied and pasted into Sensor Logger faster.
- Added a "Report an issue" link to a Google Form. It appears in the footer and under "Phone not connecting?". The form address is set in one place: `FEEDBACK_URL` in `fly.toml` for the hosted site, or the `--feedback-url` option for the laptop server. If no address is set, the link is hidden.
- Improved phone and laptop responsive layout.
- Renamed "receiver" to "server" everywhere in the code, UI, and docs.
- The container now runs as a regular user, not root.
- Removed the old SensorLog TCP prototype (code and test) and the old mount photo, which the two SVG drawings replace.
- Fixed two wording problems on the hosted site: `/health` and the push URL, when opened in a normal browser, now show hosted instructions instead of laptop ones. The header shows "Server offline" when the server can't be reached.

---

## 2026-12-09 - CNN on main

- Merged the CNN/LSTM integration into `main` (PR #4).
- Live registry loads LSTM soft-average and rotation CNN. Switching clears that room's history only.
- Hosted Fly redeploy with both models is still a separate step when ready for a public demo.

## 2026-12-09 - CNN live, final UI

- **CNN on the hosted site.** Both models can be picked on [motion-lab.fly.dev](https://motion-lab.fly.dev); each room switches on its own. Tested end to end on a phone.
- **Trying another model.** `--checkpoint` (the command `train.py` prints after a sweep) and `--ensemble-config` now replace only the matching model; the toggle keeps both. "Coming later" is gone.
- **Setup guide redesign.**
  - Step 3 splits HTTP Push into "Enable HTTP Push: Toggle ON" and "Push URL: Paste the push URL from the QR code below".
  - The wearing guide moved to the left column, so people read it before they start recording. The numbered steps are now 1 to 4.
- **QR code holds the push URL itself.** The phone's camera offers to copy it (iPhone: long-press the link, Copy Link; Android: Copy in Google Lens). Tapping it opens a "Your push URL" page with a Copy button. The push URL is also printed under the QR code on one line, to type by hand.
- **Laptops and phones.** On laptops the QR code replaces the copy box. Phones show the copy box instead, since there is nothing to scan with.
- **App look everywhere.** The push URL page, "This session ended" and "Motion Lab is full right now" use the app's header, colors and card.
- **Live view fits one screen** on laptops and projectors (1280×720 and up): the activity, the model scores and the phone card in one row, the 20-second strip below. A "How the label is decided?" button next to the model choice opens the explanation. Phones still scroll.
- **Every platform.** Troubleshooting covers the firewall on Windows, macOS and Linux, and the restart command is shown for Windows and for macOS / Linux.

## 2026-12-09 - Final consolidation of the repository

Work on the repository as a whole, not on the demo itself.

- **One branch.** The LSTM work and Cyril's CNN work were merged into `main` (PR #4). The merged `cnn` and `live-demo` branches were deleted, locally and on GitHub.
- **Audit of** `main`**.** Every function, class and test from the LSTM and CNN branches is in `main`. Cyril's `TrainingAugmentation` wrapper was replaced by the shared `Compose` pipeline. Same seed and inputs give bit-identical augmented windows for all 8 CNN configs and all 24 augmented LSTM configs, and the normalization statistics match.
- **Scores rechecked from the checkpoints.** CNN: test accuracy 0.897, macro-F1 0.896. LSTM pair: 0.921 and 0.922.
- **Removed the LSTM-to-CNN hybrid.** It was never trained, so its model code, its configs in `configs/lstm_cnn/` and its test cases are gone. The majority baseline stays, since the CNN log uses it as a reference.
- **Removed files.** The unused `configs/live` ensemble files (only `configs/live/models.yaml` is left) and `experiment_log.md` (replaced by `cnn_log.md`). `src/plot_aug_ladder.py` now writes to `outputs/lstm/aug_ladder`.
- **README rewritten** for people visiting the repo.  
  
: results first, then the live demo (hosted and laptop), setup, training, tuning, tests and deployment. Every command is shown for Windows and macOS / Linux, and phone steps cover iPhone and Android. It covers every item in the "Notes for the final rewrite" list from 2026-12-06.

## Where things stand (2026-12-09)

- **Models:** LSTM soft-average finalist (test macro-F1 0.922, default) and CNN rotation finalist (test macro-F1 0.896).
- **Live app:** remap, calibration, vote, hold time, rest check, position check and the LSTM/CNN switch, on the laptop and on the hosted site.
- **Hosted site:** live with both models, tested end to end on a phone.

> **Website (live demo):** [https://motion-lab.fly.dev](https://motion-lab.fly.dev)
