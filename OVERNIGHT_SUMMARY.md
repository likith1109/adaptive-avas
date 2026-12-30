# Overnight summary — 29 November 2026

The local training, observed-crossing evaluation, annotated replay, preserved slider demo, and documentation are complete. **Real dashcam footage and end-to-end browser playback remain blocked.** No footage or metrics were invented. All work stayed local; no downloads, system installs, hardware work, commits, or pushes were performed.

## Completed work

- Preserved the pre-existing changes to `reports/noise_robustness.csv`, `reports/results_stage2.csv`, and `config.yaml.txt`. The initial diff and config copy are in `reports/checkpoints/`; byte comparison confirmed they were unchanged by this run. Existing datasets and original model checkpoints were retained. The original app is preserved as `src/demo/experiments.py`, with only its duplicate page-configuration call removed.
- Added modular `src/crossing/` data preparation, training, evaluation, and replay code; all experiment settings live under `crossing` in `config.yaml`.
- Parsed original PIE XML frame observations and synchronized OBD speed. Used observed consecutive non-crossing-to-crossing transitions as targets. No track-level intention, track crossing labels, annotated crossing-point timestamps, future coordinates, or TTC-derived risk labels enter the crossing model.
- Split source recordings before windows: train 23 recordings / 880 tracks; validation 11 / 243; test 19 / 719. Saved recording manifests. Training-only scaling, causal derivatives/trailing smoothing/forward filling, and future-observation censoring are implemented and tested.
- Trained two sizes each of a small LSTM and current-frame MLP. LSTM uses twelve observations spaced three frames apart; MLP uses the current engineered feature vector. Its velocity/TTC features include causal backward differences. Validation selects epochs, hidden size, and thresholds; test is not used for tuning.
- Compared raw TTC, trailing-smoothed TTC, and crossing-aware escalation on identical held-out windows. Saved predictions, aggregate/per-recording metrics, validation histories, selected weights/scalers, and a comparison plot. Crossing-aware escalation is the selected LSTM threshold, so these rows intentionally have identical classification metrics.
- Made replay the default Streamlit view, with all pedestrian boxes, OBD telemetry, crossing score, warning timeline, shared seek/pause controls, and synchronized A/B audio. A is constant AVAS; B gates parameters from the existing AVAS LSTM. Raw/smoothed TTC audio modes are included. The original sliders live under Experiments; Evaluation shows the new measured table.
- Exported self-contained local HTML players, JSON provenance, and WAVs for a detected crossing, close sidewalk pass, and missed crossing. Source video can be added at the documented paths; short clips are then extracted locally with ffmpeg.
- Disabled Streamlit usage telemetry and bound the configured server to localhost. Saved stage checkpoints and logs after inspection, training/evaluation, replay, and verification.

## Measured results

Actual CPU runs used seed 42. There were 74,588 training windows (2,110 positives), 17,851 validation windows (405 positives), and 59,740 test windows (1,711 positives). Test event denominator: 179 crossings with at least one eligible preceding forecast window. Selected LSTM: hidden 16, epoch 4, threshold 0.6. Selected MLP: hidden 32, epoch 5, threshold 0.6.

| Method | Precision | Recall | F1 | Mean lead (s) | Missed / 179 | False escalations |
|---|---:|---:|---:|---:|---:|---:|
| Current-frame MLP | 0.1349 | 0.4769 | 0.2103 | 0.7942 | 76 | 654 |
| LSTM / crossing-aware | 0.1501 | 0.4851 | 0.2293 | 0.7968 | 75 | 494 |
| Raw TTC | 0.0164 | 0.1935 | 0.0302 | 0.7316 | 122 | 1,278 |
| Smoothed TTC | 0.0171 | 0.2279 | 0.0317 | 0.7245 | 115 | 1,132 |

Precision/recall/F1 are window-level observed-onset forecasts. Lead is conditional on detected events and limited to the one-second target horizon; early warnings outside that horizon are false positives. Misses are reported separately. False escalations count starts of false-positive runs, resetting at gaps, not individual frames. Exposure is 5,974 pedestrian seconds; overlapping tracks mean this is not vehicle driving time. TTC cutoffs (9 s raw, 12 s smoothed) are validation optima for onset forecasting, not safety thresholds.

The LSTM detected 104 eligible events and missed 75; precision is only 15.0%. This is a measured course-project prototype with substantial errors. No conclusion about collision prevention, calibrated probability, real-world sound level, regulatory compliance, or actual noise reduction follows. Annotation-derived walking/looking cues assume an oracle perception source. The original AVAS acoustic models were loaded successfully for synthesis but their historical regression results were not rerun.

Full values: `reports/crossing/metrics.csv`. Source-specific comparisons: `reports/crossing/per_recording_metrics.csv`. Validation candidates and epochs: `reports/crossing/training.json`. Saved test predictions: `reports/crossing/test_predictions.csv`. Figure: `reports/figures/crossing_comparison.png`.

## Verification and exact blockers

**Passed:** six regression tests covering observed targets/right censoring; no future input and gap bridging; XML causality under future perturbations; disjoint recordings; saved model/prediction/metric recomputation; exact frame/WAV duration and warning-off silence. All five aggregate method rows were independently recomputed across 19 held-out recordings. Streamlit AppTest passed default replay, crossing/sidewalk selection, Evaluation, original Experiments sliders, speed changes and MLP selection. JavaScript syntax and Node player-control tests passed for all three players (shared cursor, A/B, seek, frame HUD, restart and pause). Python compilation and changed-source whitespace checks passed. The repository-wide whitespace check flags pre-existing CSV CRLF lines; those files were deliberately preserved.

1. **No PIE footage is local.** Searches of the repo, Desktop, Downloads, Documents, Videos, and PIE archive found annotations/calibration but no matching PIE videos. The available screencasts are not PIE footage. Current bundles are explicitly `annotation_only_missing_video`. Required files for the three examples are:
   - `data/raw/pie/videos/set03/video_0002.mp4` — detected crossing, pedestrian `3_2_303`, frames 11853–11988.
   - `data/raw/pie/videos/set03/video_0010.mp4` — sidewalk pass, pedestrian `3_10_668`, frames 17881–17995.
   - `data/raw/pie/videos/set03/video_0001.mp4` — missed crossing, pedestrian `3_1_267`, frames 16939–17074.
   After providing matching footage locally, rerun `python -m src.crossing.replay`. Real-video extraction, visual alignment, and playback still need a browser check. No downloads were attempted.
2. **Sandbox denies sockets.** Streamlit server launch fails at `socket.socket(...)` with `PermissionError: [Errno 1] Operation not permitted`; even the localhost health request is denied. Chromium exits with `SIGTRAP` after `crashpad ... setsockopt: Operation not permitted (1)`. Consequently there is no verified live-server screenshot, browser media playback, audible listening check, or physical audio-latency measurement. The app harness, sample alignment checks and player logic checks do not replace those. The standalone HTML players can be opened from the normal desktop browser outside this sandbox.
3. **Environment differs from the intended stack.** Python 3.13 was not found. This run reused installed Python 3.14.10 / PyTorch 2.14 / Streamlit 1.67 packages through a workspace `.venv` `.pth`; no package was downloaded. That environment references existing local environments and is not portable. `h5py` is unavailable there, so original raw Chalmers regeneration was not attempted; new training/replay uses the existing AVAS checkpoints and needs no h5py. Full versions are in `reports/checkpoints/environment.json`.
4. **Scientific limits:** labels and features are observed annotations; no pedestrian detector is implemented. Geometric distance and TTC are monocular proxies. Model scores are uncalibrated because of class-weighted training. Evaluation excludes censored/irrelevant/gapped windows and already-crossing tracks; it is a first-onset forecast study, not all possible road situations. Examples were deliberately selected to show a detection, a failure, and a sidewalk contrast; full-test metrics remain the performance evidence.

## Exact run commands

From `/home/likithshashidhar/Desktop/adaptive-avas`:

```bash
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/avas-mpl
python -m src.crossing.train --rebuild
python -m src.crossing.evaluate
python -m src.crossing.replay
python -m unittest discover -s tests -v
python tests/check_app.py
node tests/player_clock.cjs data/processed/crossing/replays/crossing.html data/processed/crossing/replays/sidewalk_pass.html data/processed/crossing/replays/crossing_missed.html
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Run the last command in a normal desktop terminal; this sandbox cannot serve sockets. Alternatively open the generated `data/processed/crossing/replays/crossing.html` directly. Use `--rebuild` after changing feature settings or source annotations, since the parsed-track cache does not automatically invalidate itself.

## 90-second demo script

- **0–10 s:** Open Dashcam replay. Say: “This is a software-only adaptive AVAS prototype. Today the image is missing, so these are real PIE annotation and telemetry replays, not dashcam footage.” If matching footage has subsequently been verified, explain the actual source instead.
- **10–30 s:** Select Crossing and press Play. Point out the target pedestrian box, frame number, synchronized OBD speed, uncalibrated one-second crossing score, observed crossing band and warning timeline. Explain that this is a deliberately selected detected example, and that an alert more than one second early is a false onset forecast under this protocol.
- **30–45 s:** Pause/seek and switch A Constant to B Crossing-aware at the same cursor. Explain that the existing AVAS LSTM supplies B tone parameters, while the new crossing LSTM gates escalation. Audio loudness is relative to the speaker setting.
- **45–60 s:** Select Sidewalk Pass. Switch between raw/smoothed TTC and B. In this selected no-crossing track TTC stays escalated, while B stays off. Do not call this proof of safety or generalized noise reduction.
- **60–70 s:** Show Crossing Missed. Explain that B first warns after observed crossing has begun: this is an actual miss, consistent with the aggregate error count.
- **70–80 s:** Open Evaluation. Quote F1 0.229 versus MLP 0.210, 75 missed crossings out of 179, and 494 false escalation runs. Explain recording isolation and validation-only tuning.
- **80–90 s:** Open Experiments and move a speed/distance slider. Close with the next concrete gaps: locally supplied real footage, browser listening/alignment verification, and improved perception/calibration.

## Checklist for a 30–35 page report

Target **33 pages including front matter and appendices**; adjust the allocation to university counting rules. These are writing tasks, not claims that a report has already been written.

| Done? | Section | Pages | Evidence/content to include |
|---|---|---:|---|
| [ ] | Title, declaration/acknowledgments | 1 | Course details; software-only scope |
| [ ] | Abstract | 1 | Problem, observed-onset task, actual F1/misses, principal blockers |
| [ ] | Contents and figure/table lists | 1 | Generate after final pagination |
| [ ] | Introduction and objectives | 3 | EV acoustic warning problem, measurable objectives, exclusions |
| [ ] | Background and related work | 3 | ANN/MLP/LSTM, causal forecasting, TTC, PIE and AVAS; verify primary-source citations before quoting |
| [ ] | Dataset and protocol | 4 | XML/OBD schema, recording split manifest, class counts, onset definition, censorship and exclusions |
| [ ] | Methods | 5 | Feature equations/units, trailing smoothing, training-only scaler, 12-step LSTM and endpoint MLP, weighted BCE, validation search, controller/audio pipeline |
| [ ] | Implementation and reproducibility | 3 | Module diagram, config, seed, checkpoints, versions, exact commands, no future-input test |
| [ ] | Experiments and results | 4 | New metrics CSV and figure, per-recording results, lead/miss/false-run definitions, imbalance and uncertainty; keep historical TTC-derived risk results separate |
| [ ] | Demo and case studies | 2 | Detected crossing, sidewalk pass, missed crossing; honest annotation-only screenshots until footage is available |
| [ ] | Discussion and limitations | 2 | Misses, false alarms, uncalibrated scores/audio, oracle cues, geometry error, no browser/real-footage verification, no safety claims |
| [ ] | Conclusion and future work | 1 | Measured outcomes, blocked footage verification, detector and calibration work |
| [ ] | References and appendices | 3 | Verified citations, essential config/commands, test evidence, artifact index; avoid dumping source code |

Before submission: ensure every numeric result traces to an actual CSV/log, label synthesized audio and geometry proxies, distinguish illustration selection from evaluation, and replace pending footage/browser checks only after performing them.
