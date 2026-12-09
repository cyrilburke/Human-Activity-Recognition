# CNN/LSTM integration validation

Reviewed source heads: `cnn` at `763eafc13df7ff1cb8a75cd51a1d66f2671217cc`; `main`/`live-demo` at `bc548522581454c22fbfb2a74a51548ed16cf169`.

## Checks

- `python -m unittest discover -s tests`: 131 tests passed on Windows, Python 3.12, CPU PyTorch 2.15.0. Tests include model switching through HTTP, room isolation, overload rejection/recovery, grouped folds, checkpoint provenance, and immutable dataset reuse.
- Compared 70 original augmentation recipes from both source branches against the merged builder: exact tensor outputs and RNG-state parity, seeds 1 and 444, 12 windows per seed. This includes the distinct CNN noise and LSTM jitter policies.
- `node --check src/web/dashboard.js`, `git diff --check`, and merge-conflict checks passed.
- Deployment registry predictions match direct checkpoint predictions. The LSTM checkpoint files are unchanged. Only the selected CNN rotation-grid checkpoint was added; its checksum matches the original local artifact.
- The CPU deployment image built successfully. In the local hosted browser flow, selecting CNN changed the displayed probabilities and reset the timeline. The final TCP overload-draining adjustment was subsequently verified by the Windows suite; Docker Desktop became unavailable before a final image rebuild. No production deployment occurred.

## Representative memory check

Windows CPU replay with two PyTorch threads, five rooms, 150 synthetic sensor batches (1,500 samples per room), alternating CNN/LSTM selections:

| Measurement | MiB |
| --- | ---: |
| Process working set before loading models | 199.39 |
| After loading all three checkpoints | 206.05 |
| After concurrent streams | 231.25 |
| Peak working set | 231.30 |

Replay completed in 2.948 seconds. This is a short synthetic in-process test, not a production/container memory guarantee or a real-phone accuracy evaluation. Keep the existing 512 MB deployment configuration until real traffic is measured.

## Compatibility notes

- Configs now live under `configs/cnn`, `configs/lstm`, `configs/lstm_cnn`, and `configs/live`; update external scripts using old paths.
- Both Optuna entrypoints reject incompatible/unverified resumes. Start new study names for the changed ensemble CV protocol.
- New stacking evaluations use subject-disjoint folds; historical window-level CV results remain historical and are not directly comparable.
- Existing trained weights are retained; no finalist was retrained. Each model retains its own normalization. Only the rotation-grid CNN is promoted to `models/live`.
