# Human Activity Recognition: project task timeline

Planning date: November 9, 2026  
Final deadline: Thursday, December 10, 2026  
Team: Cyril + Damian  
Cyril's availability: 2-5 hours per week

## Plan and capacity

Finish a reproducible comparison of a compact 1D CNN and LSTM, then present the work through a working HAR webpage. Start with EDA and have the webpage feature-complete by December 6, leaving December 7-10 for verification, presentation, and submission.

This is a compressed version of the HAR proposal's six-week research plan, with webpage delivery now required by the user's request. Budget about 19 active hours per person over the remaining period, excluding unattended training. The teammate's availability is unconfirmed; the ownership below assumes a similar contribution. This is an estimate, not a guarantee. Aim near 4-5 hours during implementation weeks. Consistently spending only 2 hours each week leaves little room for two models, deployment, documentation, and Android integration.

Use one shared training/evaluation pipeline and one simple web application. Keep phone recordings as a planned integration path with an early feasibility gate. The webpage must still work with UCI sample windows if Android integration slips. Continuous live streaming, extra datasets, a third architecture, and broad tuning are outside the deadline scope.

## What the review established

- `ELE444_HAR_Project_Proposal.pdf` describes UCI-HAR, a 1D CNN versus LSTM comparison, subject-independent validation, six activity classes, and a report/presentation. Its embedded instructions to author Google Slides are reference content, not a request to create slides now.
- The user's current request makes the webpage a final deliverable, overriding the HAR source's earlier treatment of deployment as optional.
- The workspace currently contains a minimal README, the dataset archive, and the extracted dataset. No training code, notebooks, saved models, or webpage were present in the reviewed file inventory.
- Actual dataset root: `UCI HAR Dataset/UCI HAR Dataset/`. A basic inspection confirmed 7,352 training windows from 21 subjects and 2,947 test windows from 9 different subjects. Each partition contains nine aligned inertial files with 128 readings per row. All inspected signal values are finite. Train and test subject sets do not overlap. This was a structural audit, not completed EDA or model evaluation.
- The professor's `firefighters-app` is an Android data recorder. It can supply recordings for the webpage, but does not provide a webpage or HAR classifier.

## Weekly milestones

Hours are active work per person; the partial final week has a separate allowance. Roles are suggested and can be swapped. Both people review the split, results, and final demo.

| Dates | Cyril: suggested lead work | Teammate: suggested lead work | Shared deliverable / completion gate | Hours each |
| --- | --- | --- | --- | --- |
| Nov 9-15 | EDA: labels, class counts, subject coverage, representative signal plots; inspect recorder and try a short recording | Build the nine-channel loader; define and save subject-disjoint train/validation IDs; set up shared training configuration | EDA notebook and data contract; validated `(N,128,9)` inputs; official test data reserved; initial Android feasibility decision | 4 |
| Nov 16-22 | Implement and train compact CNN using shared pipeline; save checkpoint and learning curves | Implement and train compact LSTM using the same pipeline; save checkpoint and learning curves | Two working models with comparable validation metrics; majority-class reference; one saved window can pass through inference | 5 |
| Nov 23-29 | Review validation errors; make at most one targeted revision per model if needed; freeze model choices | Build webpage shell with sample selector, signal plot, and prediction output; connect real inference; investigate phone adapter only if feasible | Frozen configurations; webpage runs locally on UCI samples; final evaluation script and output schema ready | 3 |
| Nov 30-Dec 6 | Run final held-out evaluation for both frozen models; produce confusion matrices, macro metrics, efficiency measurements, and report figures | Finish and deploy webpage; validate upload format; complete phone adapter only if ready; add results and limitations | Feature-complete webpage, saved evaluation artifacts, report/slides draft, working demo URL and local fallback | 5 |
| Dec 7-10 | Reproduce key results, check claims and citations, rehearse explanation | Test deployment from a fresh browser, verify demo files and setup steps, rehearse walkthrough | Final webpage and source, two checkpoints, evaluation outputs, report/presentation, backup demonstration; submit Dec 10 | 2 |

November 23-29 includes Thanksgiving week, so it has a lighter allocation. If the course imposes intermediate deliverables, move the corresponding gate earlier without reducing final verification time.

## Task checklist and dependencies

### 1. EDA and data preparation — due November 15

- [ ] Create an EDA notebook with reproducible loading from the actual nested dataset root.
- [ ] Use the official training partition for exploratory decisions; restrict test inspection to structural integrity until final evaluation.
- [ ] Plot training activity counts, subject/activity coverage, and representative accelerometer/gyroscope windows for all six classes.
- [ ] Inspect missing/non-finite values, channel ranges, unusual traces, and label alignment; do not assume the nine channels share units.
- [ ] Preserve the dataset's existing windows and filtering; do not flatten all windows into one continuous recording or re-window across subjects.
- [ ] Save one participant-disjoint validation split selected from the 21 official training subjects. Check class coverage and disjoint subject IDs.
- [ ] Save the channel order and label mapping. Fit normalization only on the remaining training subjects; apply unchanged to validation/test.
- [ ] Choose a shared seed, stopping rule, metrics, experiment log format, and compact training budget.

Done when: both teammates can load the same arrays, recover the same subject split, and explain the EDA figures. Later tasks depend on this data contract.

### 2. CNN and LSTM — due November 22

- [ ] Implement one compact CNN and one compact LSTM with identical inputs, labels, normalization, and split assignments.
- [ ] Verify output dimensions and a small training run before full training.
- [ ] Record a majority-class reference, with its class chosen from training labels only.
- [ ] Train both models with the same maximum epoch allowance and early-stopping policy; save the best validation checkpoints.
- [ ] Save train/validation curves, configurations, software versions, seeds, and validation accuracy/macro-F1.
- [ ] Implement one prediction function used by both offline evaluation and the webpage; save normalization with the model artifacts.

Done when: each model predicts a six-class output for a saved example and the other teammate can reproduce the run. Training runtime is separate from active work and may require unattended laptop/Colab sessions.

### 3. Select models and build the webpage — due November 29

- [ ] Compare validation results and investigate obvious failures before changing architecture.
- [ ] Limit revisions to a small, equal budget per architecture. Repeat seeds only if time remains; state single-run limitations if applicable.
- [ ] Freeze both final checkpoints and preprocessing before viewing final test performance.
- [ ] Select the default webpage model using validation performance and measured runtime, not test-set tuning.
- [ ] Build a sample selector, sensor trace plot, predicted activity, and six class scores using actual model inference.
- [ ] Define a supported upload format with exact dimensions/channel order/units and provide a downloadable example.
- [ ] Prove one complete path: saved UCI window -> saved preprocessing -> model -> webpage prediction.

Done when: the local webpage produces real predictions. This gate protects the final product from phone-recording delays.

### 4. Evaluate, integrate, and deploy — due December 6

- [ ] Perform one final evaluation round for each frozen model on the official held-out test subjects. Do not tune against these scores.
- [ ] Export accuracy, per-class and macro precision/recall/F1, both 6x6 confusion matrices, and learning curves.
- [ ] Measure parameter count, training duration, saved model size, and per-window inference latency under the same hardware/timing protocol. Record warm-up and batch size.
- [ ] Explain observed errors, including sitting/standing or upstairs/downstairs confusion if supported by results. Do not assume these errors occur.
- [ ] Add a concise model-comparison/results view and limitations to the webpage.
- [ ] Reject malformed uploads with clear messages; verify model/scaler versions and channel order agree.
- [ ] Deploy and test the public URL early in this week; preserve a working local launch path.
- [ ] Assemble the report/presentation from the saved experiment outputs, with dataset and reused-code attribution.

Done when: the hosted webpage works, the displayed results match the saved outputs, and both teammates can demonstrate it. No new features after December 6.

### 5. Verify and deliver — December 7-10

- [ ] Open the webpage on another device/browser and run at least one valid example and one invalid upload.
- [ ] Check webpage predictions agree with the offline prediction function for the same input.
- [ ] Confirm all six output labels map correctly and charts/results are legible.
- [ ] Verify setup and launch instructions from a clean environment or fresh installation.
- [ ] Rehearse a short walkthrough: problem -> EDA -> fair comparison -> webpage prediction -> limitations.
- [ ] Keep known-good demo files, screenshots/video, checkpoints, and a local fallback available.
- [ ] Submit the required webpage link, code, report, and presentation by December 10; verify the course's exact submission time separately.

## Using the professor's Android project

Intended flow:

`Android recording -> export file -> validated preprocessing/windowing -> HAR model -> webpage activity results`

The reviewed recorder has issues that must be addressed before using its output as accelerometer/gyroscope data:

1. `onSensorChanged` copies the same event's three values into the accelerometer, gyroscope, and magnetometer fields without checking sensor type. Dispatch events by sensor type and retain separate timestamped streams.
2. The app registers `SENSOR_DELAY_NORMAL`; do not assume this produces the UCI dataset's 50 Hz sampling. Inspect actual intervals, request an appropriate rate, and align/resample streams with gap checks. Reject inadequate recordings rather than treating interpolation as recovered data.
3. The recorder's acceleration/gyroscope/magnetometer columns are not the model's nine UCI channels. The model expects total acceleration, body acceleration, and gyroscope, each with x/y/z. Magnetometer values cannot replace body acceleration.
4. Define units, axis conventions, placement, filtering/body-gravity separation, timestamps, and 128-sample windows. Reproduce the documented UCI preprocessing as closely as practical and explicitly document remaining differences. Apply the training scaler only after conversion.
5. Check build compatibility, sensor availability, recording start/stop behavior, and export access on the actual Android phone. Add activity/session labels for controlled demonstration recordings.

Time limit: use roughly 45-60 minutes during week 1 to assess the build/recording path. If workable, prioritize a short labeled sample and adapter work during weeks 2-3 using remaining time. By November 29, require credible sensor separation, timing, and preprocessing before including phone uploads in the final demo. Otherwise deliver the webpage using UCI examples and supported preprocessed-window uploads, and document Android integration as unfinished. This preserves the required webpage while making the integration limitation explicit.

Personal recordings are a small external demonstration, not additional UCI test data. Report their behavior separately. Good UCI accuracy does not establish accuracy on arbitrary phone placements or activities; running and fall detection are outside the six trained labels.

## Final webpage acceptance criteria

- A user can open the webpage, select a provided example, run the trained model, and see the predicted activity and sensor trace.
- A documented sample-window upload works and malformed inputs are rejected. Raw Android uploads are advertised only after the adapter passes its gate.
- The interface lists the six supported activities and distinguishes prediction from known sample labels.
- Class scores are identified as model scores/probabilities, without claiming calibrated certainty.
- The results view shows actual CNN/LSTM comparison metrics and explains the chosen default model.
- Dataset provenance, professor's reused code, preprocessing assumptions, and controlled-dataset limitations are credited/documented.
- The deployed app and local fallback use the saved model and normalization artifacts consistently.

## Collaboration and time controls

- Use separate branches/clones as appropriate and short teammate-reviewed pull requests for loader, models, and webpage changes.
- Hold one 15-minute weekly check-in, counted within the time allowance: completed evidence, blocker, next milestone.
- Log each experiment with a run ID, owner, seed, subject split, model/configuration, validation metrics, duration, and artifact locations.
- If time slips, remove optional phone integration, repeated seeds, and extra tuning before compromising the two-model comparison, subject-disjoint evaluation, or functional webpage.
- At only 2 hours per person per week, keep one compact configuration per model and a minimal webpage; feasibility still depends on setup/debugging time. Reassess after week 1 rather than promising all integrations at that budget.

## Reviewed sources

- Local airport proposal: `C:/Users/cyrbu/Downloads/EGR 444 - Final Project Proposal.pdf` (10 pages).
- Local HAR proposal source: `C:/Users/cyrbu/Downloads/ELE444_HAR_Project_Proposal_Codex_Source.pdf` (5 pages).
- Local dataset: `UCI HAR Dataset/UCI HAR Dataset/README.txt`, `features_info.txt`, labels, subject IDs, and all 18 inertial-signal files.
- [Professor's repository and README](https://github.com/mchiovaro/firefighters-app).
- [Recorder implementation](https://github.com/mchiovaro/firefighters-app/blob/35f428d450c396542f5f8403dbcf2ddff1b12000/app/src/main/java/com/example/firefighters/LaunchRecordingActivity.java), reviewed at repository tree commit `35f428d450c396542f5f8403dbcf2ddff1b12000`.
- [Android build configuration](https://github.com/mchiovaro/firefighters-app/blob/35f428d450c396542f5f8403dbcf2ddff1b12000/app/build.gradle).

Only planning documentation was added for this request. No models have been trained, no application changes have been made, and no website has been deployed.
