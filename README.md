# Adaptive AVAS — Adaptive Acoustic Vehicle Alerting System for EVs

This AIDNN course project uses pedestrian tracks and vehicle motion to adapt EV warning sounds. Install Python 3.13 and the dependencies in requirements.txt, then follow Setup Instructions and Reproducing Each Stage below. The repository excludes datasets, weights and generated replay media. Stage 2 and Stage 3 regenerate the risk models under models/. Run the crossing rebuild and replay commands after preparing PIE to populate the default demo.

## Two prediction tasks

- **Risk and sound control.** A shared MLP (128 → 64 → 32) or a 48-unit LSTM over 20 frames feeds a four-class risk head and regression outputs for volume, pitch and repetition rate. Risk labels come from distance and time-to-collision rules. High classification scores measure agreement with these rules.
- **Crossing forecast.** The current-frame MLP and 12-step LSTM estimate whether crossing starts within one second. On the saved test split the LSTM detected 104 of 179 eligible crossings with 494 false escalations and window F1 of 0.2293. The MLP detected 103 with 654 false escalations and F1 of 0.2103. See [aggregate metrics](reports/crossing/metrics.csv).

The default Streamlit view is synchronized PIE replay; the original slider demo is under **Experiments**. A separate small LSTM and current-frame MLP now forecast **observed crossing onset within one second**. See [OVERNIGHT_SUMMARY.md](OVERNIGHT_SUMMARY.md) for measured results, blockers, a 90-second demo script, and the report checklist.

**Replay status:** The default is a **14-second Crossing scene**, using pedestrian `3_2_303` in local PIE `set03/video_0002.mp4`, source frames **11763–12182** inclusive (420 frames at 30 fps). Recorded crossing onset is frame **11943**, six seconds into the scene, followed by eight seconds of footage. The original frames 11853–11988 remain available as **Crossing close-up · 4.53 s**. The source's complete-download evidence remains in crossing-video-verification.json (local only). All six crossing-labeled tracks in this recording were reviewed (four have consecutive observed onsets; two have annotation gaps across the state change); selection is qualitative only. Selection, timing and verification (local only) includes the exact warning episodes. Models, thresholds, held-out evaluation and original short media are unchanged. Sidewalk pass and missed crossing still lack footage.


## Standalone Dashcam Lab — presentation launch

From the project root, run one command:

```bash
.venv/bin/python -m src.crossing.lab
```

Open **http://127.0.0.1:8765/**. The launcher builds the local gallery from existing replay data and verified substitutes, serves only the lab output, and starts Streamlit on port 8503 if it is not already running. Evaluation and Experiments links open the corresponding Streamlit view. Ctrl+C stops the lab and any Streamlit companion it started; it leaves a pre-existing Streamlit instance alone. Use `--build-only` to generate the lab without starting servers. No package installation, training, threshold tuning, evaluation write or video download is performed.

The gallery contains three real-footage cards. Each opens the shared tested player with a larger presentation layout, A/B audio, half-speed and seek controls below the footage, and one timeline with separate Constant, Adaptive and PIE crossing rows. Selecting audio never changes which controller's trace is shown. The original 4.53-second close-up is inside Crossing. Unverified originals are listed separately from playable scenes.

| Scene | Source and pedestrian | Inclusive source frames | Duration | Actual model outcome |
|---|---|---|---|---|
| Crossing | `set03/video_0002`, `3_2_303` | 11763–12182 | 14.00 s | Continuous through-onset alert enables at 5.37 s, 0.63 s before recorded onset. |
| Sidewalk Pass (substitute) | `set03/video_0002`, `3_2_276` | 3626–3903 | 9.27 s | Non-crossing annotations throughout the track; adaptive warning OFF throughout this fully scored interval. |
| Crossing Missed (substitute) | `set03/video_0002`, `3_2_289` | 5741–6100 | 12.00 s | No adaptive warning in the fully scored second before onset at frame 5921 (6.00 s); first post-onset warning at frame 5926 (6.17 s), 0.17 s late. |

These are qualitative selections, not additional evaluation metrics. Substitutes were accepted only after checking the local source SHA-256 against the previously verified official download, XML recording ID/frame count, raw versus cached track observations, and the unchanged model outputs (including agreement with saved eligible held-out predictions). The original `video_0001.mp4` and `video_0010.mp4` in Downloads were zero bytes with partial downloads at inspection; neither was promoted to a verified source. The three original replay bundles and long scene remain unchanged.

Firefox tests exercise all three scenes at 1366×768 and 1280×720, including real playback/seek/A-B at normal and half speed, late-warning state at onset, static comparative timelines, and the optional close-up. The test always closes its isolated Firefox browser. Evidence: dashcam-lab-verification.json (local only), Firefox report (local only), and gallery screenshot (local only). Subjective listening remains unverified.

## Exact local commands

Run from the repository root. Use the setup instructions below to create your local environment.

```bash
cd /home/likithshashidhar/Desktop/adaptive-avas
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/avas-mpl

# Full observed-crossing rebuild, training, validation tuning, and held-out evaluation.
python -m src.crossing.train --rebuild

# Recheck all aggregate metrics and produce per-recording comparisons without retraining.
python -m src.crossing.evaluate

# Build synchronized examples, WAVs, manifests, and self-contained offline HTML players.
python -m src.crossing.replay

# Rebuild only the long qualitative scene using the saved models and thresholds.
python -m src.crossing.scene

# Verified checks.
python -m unittest discover -s tests -v
python tests/check_app.py
node tests/player_clock.cjs data/processed/crossing/replays/crossing.html data/processed/crossing/replays/sidewalk_pass.html data/processed/crossing/replays/crossing_missed.html

# On your normal desktop terminal, outside the restricted execution sandbox:
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Visit `http://127.0.0.1:8501`. Local binding and disabled usage telemetry are also configured in `.streamlit/config.toml`. To view without a server, open `data/processed/crossing/replays/crossing_scene.html` in a browser; the original `crossing.html` close-up, `sidewalk_pass.html` and `crossing_missed.html` are also self-contained. Browser audio requires pressing Play. A/B changes retain the playback cursor; seeking, telemetry, boxes, warning timeline, and audio use the same audio clock. No external player assets are loaded.

On another machine, provision the packages in `requirements.txt` in a local Python environment from already-available packages/wheels. The machine-specific `.pth` environment is not a portable dependency lock. No package installation is needed to use the current workspace environment.

## Replay console and browser regression

The player keeps the last decoded dashcam frame and its matching PIE boxes while seeking or buffering. Only one seek is issued at a time; newer slider targets replace the queued target. Normal playback uses the video clock with bounded drift correction instead of repeatedly seeking at every animation tick. Loading and media errors remain visible.

The two AVAS buttons compare unchanged controller outputs at the same playback position. The **0.5× speed** option slows the audio schedule and video together while preserving tone pitch. **Onset −2 s** jumps to scene time 4.00 s. The side panel distinguishes model score/warning from recorded OBD speed and PIE annotations. Raw telemetry, diagnostic TTC audio and provenance remain expandable.

The long scene uses six seconds before crossing and eight after, with inference run on the complete preceding track history before display trimming. The chosen track is annotated throughout this scene. The builder also supports footage outside a selected track: target boxes are not extrapolated, scores/annotations/warnings are null, unavailable timeline intervals are hatched, and adaptive audio is silent there without claiming a predicted OFF. Recorded OBD speed may remain available independently.

Every real OFF gap is preserved. Constant AVAS is enabled for all 14 seconds. Crossing-aware AVAS has earlier bursts beginning at 0.93 s, including a longer 3.20–4.60 s episode. The continuous episode through onset is **5.37–8.03 s**, enabling 0.63 s before observed crossing at 6.00 s; later output contains intermittent short bursts through the clip end. These post-onset scores are outside the pre-onset forecasting task. The main episode's first nonzero WAV sample is at 5.409 s (0.591 s before onset); beep gating can delay waveform onset after controller enable. The lead callout describes controller enable, not acoustic perception. Full episode endpoints are in crossing-scene-timing.json (local only); end times are exclusive. These are selected-example timings, not aggregate metrics.

With the app running, use `.venv/bin/python tests/browser_scene.py http://127.0.0.1:8503` for the real Chrome checks at both speeds. `tests/browser_replay.py` checks the optional close-up and buffering/error behavior. `tests/browser_firefox.py` documents the isolated Firefox BiDi setup for the long scene. Tests use the existing local browsers and packages and never download dependencies. Browser reports and screenshots are in `reports/checkpoints/`. Subjective listening remains a manual check.

## Enable actual PIE dashcam footage locally

The generated examples identify these source recordings. Put the corresponding original videos at:

```text
data/raw/pie/videos/set03/video_0002.mp4  # scene: 11763–12182; optional close-up: 11853–11988
data/raw/pie/videos/set03/video_0010.mp4  # sidewalk pass: frames 17881–17995
data/raw/pie/videos/set03/video_0001.mp4  # missed crossing: frames 16939–17074
```

Then rerun `python -m src.crossing.replay`. The builder uses the original source frame number / configured 30 fps for frame alignment, cuts only each configured replay interval with the locally installed ffmpeg, and overlays every visible annotated pedestrian in that recording. AVI/MOV/WebM sources with the same base name are also supported. Do not rename an unrelated video to match these recordings. Until matching footage exists, status stays `annotation_only_missing_video`. No video is downloaded automatically.

## Observed-crossing protocol and measured results

This task is separate from the original TTC-derived risk/acoustic regression task below. It parses the original per-frame XML `cross` annotations and OBD telemetry; it does **not** use track crossing labels, annotated intention probabilities, crossing timestamps, future geometry, or the old processed dataset as inputs.

- Source recordings are assigned **before window construction**: train sets 01/02/04 (23 recordings), validation sets 05/06 (11), test set 03 (19). There is no recording overlap. Manifests include pedestrian counts and recording IDs.
- Forecast samples end while the pedestrian is observed non-crossing and before the first observed crossing. Positive = a consecutive observed `0 → 1` transition in `(t, t+1 s]`. Negatives require the complete next second to be observed. Gaps, irrelevant labels, already-crossing history, and right-censored negatives are excluded. Events without an eligible preceding forecast window are outside the reported event denominator.
- LSTM: 12 observations spaced 3 frames apart (1.1 seconds of history); current-frame MLP: only the endpoint feature vector. Both see normalized box position/size, causal image velocity, current OBD speed, geometric distance/TTC proxies, and observed walking/looking/occlusion cues. “Current-frame” describes the MLP input: engineered velocity/TTC themselves use current and previous observations. Annotation cues are oracle observations, not an implemented vision detector.
- Trailing distance smoothing, backward differences, and forward-only telemetry filling are causal. Normalization and class weights are fitted on training windows only. Hidden sizes 16/32, early stopping epochs, probability thresholds, and TTC thresholds are tuned on validation recordings only. Fixed seed: 42; deterministic CPU training.
- Weighted BCE addresses class imbalance, so displayed crossing probabilities are **uncalibrated scores**. Selected LSTM: hidden size 16, epoch 4, threshold 0.6. Selected MLP: hidden size 32, epoch 5, threshold 0.6.

Actual held-out results on **59,740 windows** (1,711 positives), with **179 eligible crossing events**:

| Method | Precision | Recall | F1 | Mean lead, detected events (s) | Missed crossings | False escalations |
|---|---:|---:|---:|---:|---:|---:|
| Current-frame MLP | 0.1349 | 0.4769 | 0.2103 | 0.7942 | 76 | 654 |
| Small LSTM / crossing-aware | 0.1501 | 0.4851 | 0.2293 | 0.7968 | 75 | 494 |
| Raw TTC (≤9 s) | 0.0164 | 0.1935 | 0.0302 | 0.7316 | 122 | 1,278 |
| Smoothed TTC (≤12 s) | 0.0171 | 0.2279 | 0.0317 | 0.7245 | 115 | 1,132 |

All methods use the **same eligible held-out windows**, including the same observed pedestrian tracks. Precision/recall/F1 are window-level onset forecasts, not collision-risk labels. Lead time is the earliest correct warning **within the one-second horizon**, conditional on detection; misses are reported separately. A false escalation is the start of a contiguous false-positive run, reset at gaps; it is not a count of false-positive frames. Exposure is 5,974 **pedestrian seconds**, with simultaneous tracks counted separately, not driving time. Raw/smoothed TTC thresholds above are validation optima for this onset task, not safety thresholds. The crossing-aware escalation rule is exactly the selected LSTM threshold, so its classification metrics equal the LSTM's; it is not an additional independent model.

The existing AVAS LSTM supplies the pitch/volume/repetition parameters for B, raw TTC, and smoothed TTC audio. A uses a configured constant tone. The new crossing model gates B escalation. Acoustic regression quality was not reevaluated in this run; the old AVAS checkpoints have their original training protocol. Audio amplitude is relative, not calibrated dB SPL. These results do not establish collision avoidance, legal compliance, or reduced real-world noise.

## Local outputs and verification

- `models/crossing/{lstm,mlp}.pt`: separate weights, scaler statistics, thresholds, feature order and configuration.
- `data/processed/crossing/split_manifest.json` and `tracks.pkl`: recording splits and parsed causal features. Use `--rebuild` after changes to data or feature configuration; the default cache does not detect such changes automatically.
- `reports/crossing/metrics.csv`, `per_recording_metrics.csv`, `test_predictions.csv`, `training.json`, `counts.json`: measured results, per-window predictions, validation candidates, epochs and class counts.
- `reports/figures/crossing_comparison.png`: held-out precision/recall/F1 plot.
- `data/processed/crossing/replays/`: a long Crossing scene, the original short close-up, two annotation-only examples, and a provenance manifest. Examples are intentionally selected to illustrate a detected crossing, a missed crossing, and a close sidewalk pass; they are not a random performance sample. The missed example warns only after crossing starts.
- `reports/checkpoints/`: stage checkpoints, original uncommitted-work backup, training/replay/test logs, environment details and verification status. Existing risk/noise CSV edits and checkpoints were preserved. No git commit or push was made.

The original six regression tests passed: observed onset/censoring, no future input/gap bridging, causal XML features under future perturbation, disjoint recordings, checkpoint/prediction/metric recomputation, and exact WAV/frame alignment including silence. Streamlit AppTest passed both replay scenarios, evaluation, original sliders and MLP selection. After adding the Crossing footage, WAV/frame alignment was checked again, and Node checks passed the player control clock, A/B cursor preservation, seeking, frame HUD, restart, play/pause state, and appropriate video labeling for all three players, plus video seek/drift synchronization for Crossing. All 136 real-video frames were compared with an independent source extraction. Real-browser replay checks now pass in headless Chrome and Firefox against the running app. Chrome also verifies queued rapid seeks, retained image/boxes during a forced unready frame, visible playback errors, and a closed console that fits 1366×768 and 1280×720 without scrolling. **Human listening and physical loudness remain unverified.**

---

## Original risk/acoustic project documentation (preserved)

The following text describes earlier work and its original claims. Its historical numerical results were not rerun or adopted as observed-crossing results during this run.

# Adaptive AVAS: AI-Based Acoustic Vehicle Alerting System for Electric Vehicles

Electric vehicles (EVs) operate near-silently at low urban speeds ($0\text{–}30\text{ km/h}$), posing an elevated collision risk to pedestrians who rely on auditory cues. Conventional Acoustic Vehicle Alerting Systems (AVAS) emit a constant or purely speed-indexed warning sound regardless of whether a pedestrian is nearby, creating unnecessary urban noise pollution when streets are clear while failing to escalate urgency during sudden close-range encounters. This project develops a multi-head Artificial Neural Network (MLP and temporal LSTM) for an **adaptive AVAS** that jointly predicts a 4-class pedestrian collision risk level (`none`, `low`, `medium`, `high`) and continuous acoustic warning parameters (**volume in dB SPL**, **pitch in Hz**, and **repetition rate in Hz**). The pipeline is grounded in real urban driving kinematics from the **Pedestrian Intention Estimation (PIE)** dataset ($1,842$ pedestrian tracks, $738,970$ annotated bounding-box frames) combined with real empirical acoustic pass-by measurements from the **Chalmers University EV AVAS dataset** across three production EVs (Tesla Model Y, Volkswagen ID.3, and Nissan Leaf).

---

## Key Finding

> **Why Temporal Neural Models Beat Hard Rules Under Real-World Sensor Imprecision:**
>
> On noise-free test data, a simple threshold rule-based classifier and a Random Forest achieve **100.0% Macro-F1** simply because the ground-truth risk labels are defined by crisp Time-To-Collision (TTC) and distance cutoffs. However, real automotive monocular cameras and radar sensors suffer from frame-to-frame bounding-box jitter and range-estimation noise.
>
> When realistic **30% Gaussian sensor noise** is injected into the test split's pedestrian distance and TTC inputs (without retraining any model), single-frame models that rely on sharp decision boundaries collapse: **Threshold Rule-Based and Random Forest Macro-F1 plunge by 42.97 percentage points** ($1.0000 \rightarrow 0.5703$), and the **single-frame Multi-Head MLP drops by 26.48 percentage points** ($0.9965 \rightarrow 0.7317$). In contrast, the **20-frame temporal Multi-Head LSTM degrades by only 6.13 percentage points** ($0.9850 \rightarrow 0.9237$ Macro-F1) and maintains the lowest acoustic volume regression error under noise (**1.59 dB MAE** vs. **2.73 dB** for MLP and **4.19 dB** for Random Forest). By integrating 20 consecutive frames ($0.67\text{ s}$) of approach kinematics, the LSTM naturally filters out single-frame sensor spikes and detects vehicle motion-onset transitions before single-frame TTC drops across a hard threshold.

---

## Required External Datasets (Not Included in Repo)

Due to file size and dataset licensing, the raw **PIE** and **Chalmers AVAS** datasets are not committed to version control. Download and place them in the exact directory structure below before running Stage 1:

1. **PIE (Pedestrian Intention Estimation) Annotations & Camera Calibration**
   - **Download:** [https://github.com/aras62/PIE](https://github.com/aras62/PIE) (clone or download `annotations/`, `annotations_attributes/`, `annotations_vehicle/`, and `camera_params/calibration_data.json` from the official repository).
   - **Target Location:**
     ```text
     data/raw/pie/
     ├── annotations/
     │   ├── annotations/            # set01..set06/*_annt.xml
     │   ├── annotations_attributes/ # set01..set06/*_attributes.xml
     │   └── annotations_vehicle/    # set01..set06/*_obd.xml
     └── camera_params/
         └── calibration_data.json   # Intrinsic camera matrix K and distortion coeffs D
     ```

2. **Chalmers University EV AVAS Acoustic Measurements**
   - **Download:** [https://doi.org/10.5281/zenodo.10610491](https://doi.org/10.5281/zenodo.10610491) (*Acoustic Vehicle Alerting System (AVAS) sounds and pass-by measurements*, Zenodo record `10610491`, download `measurements.zip` and extract the `avas/*.mat` files).
   - **Target Location:**
     ```text
     data/raw/chalmers/
     ├── vehicleA_AVAS_forwards.mat  # Tesla Model Y (fs = 51,200 Hz)
     ├── vehicleB_AVAS.mat           # Volkswagen ID.3 (fs = 51,200 Hz)
     └── vehicleC_AVAS_forwards.mat  # Nissan Leaf (fs = 51,200 Hz)
     ```

---

## Setup Instructions

Requires **Python 3.13** (compatible with Python 3.10+).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Windows (CMD)
.\.venv\Scripts\activate.bat

# macOS / Linux
source .venv/bin/activate

# 2. Install all project dependencies
pip install -r requirements.txt
```

---

## Reproducing Each Stage (End-to-End Pipeline)

All hyperparameters, thresholds, file paths, and random seeds (`seed: 42`) are centrally configured in `config.yaml`. Run the pipeline stages in order from the project root:

### Stage 1 — Parse PIE Annotations & Vehicle OBD Kinematics
Parses pedestrian bounding boxes, crossing/intention attributes, and ego-vehicle OBD speed/GPS/heading across all 6 PIE sets (`set01`–`set06`, $53$ videos, $909,480$ video frames, $1,842$ pedestrian tracks) without processing raw video:
```bash
python src/data/load_pie_annotations.py
```

### Stage 1b — Build Training Dataset (PIE Kinematics + Chalmers AVAS Targets)
Approximates pedestrian distance via pinhole camera geometry ($d = (f_y \cdot 1.7\text{ m}) / h_{\text{px}}$), clips sensor speed outliers $> 120\text{ km/h}$, computes consecutive-frame relative closing speed and TTC, extracts speed-indexed acoustic profiles from the 3 Chalmers EVs, assigns risk labels, performs a zero-leakage track-level train/val/test split ($70\% / 15\% / 15\%$ by `ped_id`), and saves `data/processed/avas_dataset.csv` ($738,970$ rows):
```bash
python -m src.data.build_avas_dataset
```

### Stage 2 — Train & Evaluate Baselines and Multi-Head PyTorch MLP
Trains and evaluates four baselines (`Constant-AVAS`, `Threshold Rule-Based`, `Logistic + Linear Reg`, `Random Forest`) alongside the `Multi-Head PyTorch MLP` on the held-out test split ($108,070$ frames across $277$ unseen tracks). Saves model checkpoints to `models/`, metrics to `reports/results_stage2.csv`, and confusion matrix figures to `reports/figures/`:
```bash
python -m src.models.train_and_evaluate
```

### Stage 2.5 — Sensor Noise-Robustness Ablation (No Retraining)
Evaluates all trained models on the test split under $0\%, 5\%, 10\%, 20\%, \text{and } 30\%$ Gaussian sensor noise injected into `ped_distance_m` and `ttc_s` (keeping ground-truth labels clean). Saves raw numbers to `reports/noise_robustness.csv` and degradation curves to `reports/figures/noise_robustness.png`:
```bash
python -m src.evaluate.noise_robustness
```

### Stage 3 — Train & Evaluate Temporal Multi-Head LSTM (20-Frame Sliding Windows)
Builds 20-frame causal sequences per pedestrian track, trains the `Multi-Head PyTorch LSTM` (`models/multihead_lstm.pt`), appends clean test metrics to `reports/results_stage2.csv`, runs the $0\%\text{–}30\%$ noise-robustness ablation to update `reports/noise_robustness.csv` and `reports/figures/noise_robustness.png`, and evaluates the stationary-EV motion-onset scenario (`reports/figures/motion_onset_case.png`):
```bash
python -m src.models.lstm
```

### Interactive Demo — Streamlit Live Adaptive AVAS App
Launches an interactive browser demo supporting live switching between the **LSTM** and **MLP** models, real-time kinematic sliders, a rolling 20-frame temporal buffer with optional approach interpolation, live sensor-noise injection, a one-click motion-onset scenario, and in-browser synthesized WAV warning audio:
```bash
streamlit run app.py
```

---

## Results Summary

### Clean Test-Split Performance (`reports/results_stage2.csv`, 0% Sensor Noise, $N = 108,070$)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | F1 (`none`) | F1 (`low`) | F1 (`medium`) | F1 (`high`) | Volume MAE (dB) | Pitch MAE (Hz) | Repetition Rate MAE (Hz) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Constant-AVAS** | 0.3366 | 0.0841 | 0.2500 | 0.1259 | 0.0000 | 0.0000 | 0.5036 | 0.0000 | 10.7952 | 76.6689 | 0.5428 |
| **Threshold Rule-Based** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 8.0115 | 42.0070 | 0.1865 |
| **Logistic + Linear Reg** | 0.9102 | 0.9061 | 0.9126 | 0.9091 | 0.9046 | 0.8963 | 0.9001 | 0.9356 | 3.9188 | 37.7522 | 0.2780 |
| **Random Forest** | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | **0.5909** | **3.3908** | **0.0274** |
| **Multi-Head PyTorch MLP** | 0.9964 | 0.9969 | 0.9962 | 0.9965 | 0.9969 | 0.9970 | 0.9957 | 0.9964 | 0.8640 | 5.8341 | 0.0531 |
| **Multi-Head PyTorch LSTM** | 0.9855 | 0.9845 | 0.9855 | 0.9850 | 0.9819 | 0.9838 | 0.9850 | 0.9892 | 1.1738 | 13.1700 | 0.0942 |

---

### Sensor Noise-Robustness Ablation (`reports/noise_robustness.csv`, 0%–30% Noise on Distance & TTC)

#### Classification Macro-F1 Across Sensor Noise Levels
| Model | 0% Noise | 5% Noise | 10% Noise | 20% Noise | 30% Noise | Absolute Drop ($0\% \rightarrow 30\%$) | Relative Drop |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Constant-AVAS** *(trivial baseline)* | 0.1259 | 0.1259 | 0.1259 | 0.1259 | 0.1259 | 0.0000 | 0.00% |
| **Threshold Rule-Based** | 1.0000 | 0.8847 | 0.7955 | 0.6650 | 0.5703 | -0.4297 | -42.97% |
| **Random Forest** | 1.0000 | 0.8847 | 0.7956 | 0.6650 | 0.5703 | -0.4297 | -42.97% |
| **Multi-Head PyTorch MLP** | 0.9965 | 0.9533 | 0.9084 | 0.8151 | 0.7317 | -0.2648 | -26.57% |
| **Logistic + Linear Reg** | 0.9091 | 0.8948 | 0.8605 | 0.7714 | 0.6910 | -0.2181 | -23.99% |
| **Multi-Head PyTorch LSTM** | 0.9850 | **0.9785** | **0.9696** | **0.9477** | **0.9237** | **-0.0613** | **-6.22%** |

#### Regression MAE at 0% vs. 30% Sensor Noise
| Model | Volume MAE @ 0% (dB) | Volume MAE @ 30% (dB) | Pitch MAE @ 0% (Hz) | Pitch MAE @ 30% (Hz) | Repetition Rate MAE @ 0% (Hz) | Repetition Rate MAE @ 30% (Hz) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Constant-AVAS** | 10.7952 | 10.7952 | 76.6689 | 76.6689 | 0.5428 | 0.5428 |
| **Threshold Rule-Based** | 8.0115 | 8.9849 | 42.0070 | 59.1165 | 0.1865 | 0.3807 |
| **Logistic + Linear Reg** | 3.9188 | 4.4805 | 37.7522 | 42.9746 | 0.2780 | 0.3124 |
| **Random Forest** | **0.5909** | 4.1929 | **3.3908** | 35.3532 | **0.0274** | 0.2868 |
| **Multi-Head PyTorch MLP** | 0.8640 | 2.7297 | 5.8341 | 21.4483 | 0.0531 | 0.1979 |
| **Multi-Head PyTorch LSTM** | 1.1738 | **1.5874** | 13.1700 | **16.9620** | 0.0942 | **0.1187** |

---

## Project Structure

```text
adaptive-avas/
├── AGENTS.md                           # Project conventions and engineering rules
├── README.md                           # Project documentation and reproduction guide
├── requirements.txt                    # Python package dependencies
├── config.yaml                         # Central configuration (seeds, paths, thresholds, hyperparameters)
├── app.py                              # Interactive Streamlit adaptive AVAS demo application
├── data/
│   ├── raw/
│   │   ├── pie/                        # PIE XML annotations & camera calibration JSON (external)
│   │   │   ├── annotations/
│   │   │   └── camera_params/calibration_data.json
│   │   └── chalmers/                   # Chalmers EV AVAS .mat pass-by recordings (external)
│   └── processed/
│       ├── avas_dataset.csv            # Merged training/evaluation dataset (738,970 rows)
│       └── chalmers_avas_speed_profiles.csv # Extracted 3-vehicle speed-indexed acoustic profiles
├── models/
│   ├── linear_baseline.pkl             # Trained Logistic + Linear Regression baseline + scalers
│   ├── random_forest_baseline.pkl      # Trained Random Forest classifier + regressor baseline
│   ├── multihead_mlp.pt                # Trained Multi-Head PyTorch MLP checkpoint
│   └── multihead_lstm.pt               # Trained 20-frame Multi-Head PyTorch LSTM checkpoint
├── reports/
│   ├── results_stage2.csv              # Clean test-split evaluation table across all 6 models
│   ├── noise_robustness.csv            # Sensor noise-robustness ablation metrics (0%..30% noise)
│   └── figures/
│       ├── confusion_matrices_stage2.png # Test-split confusion matrices for Stage 2 models
│       ├── confusion_matrix_mlp.png      # Detailed confusion matrix for Multi-Head PyTorch MLP
│       ├── noise_robustness.png          # Macro-F1 & regression MAE degradation curves (6 models)
│       └── motion_onset_case.png         # Temporal LSTM vs. MLP on stationary-EV motion onset
└── src/
    ├── data/
    │   ├── load_pie_annotations.py     # Stage 1: PIE XML parser (bboxes, OBD speed/GPS, attributes)
    │   └── build_avas_dataset.py       # Stage 1b: Distance/TTC calculation, Chalmers extraction, track split
    ├── models/
    │   ├── baselines.py                # Stage 2: Constant-AVAS, Threshold, Linear, and RF baselines
    │   ├── mlp.py                      # Stage 2: Multi-Head PyTorch MLP architecture & training loop
    │   ├── train_and_evaluate.py       # Stage 2: Unified training, evaluation, and plotting pipeline
    │   └── lstm.py                     # Stage 3: 20-frame Multi-Head PyTorch LSTM & motion-onset evaluation
    ├── evaluate/
    │   └── noise_robustness.py         # Stage 2.5: Gaussian sensor noise injection & ablation study
    └── demo/
        ├── audio.py                    # Real-time harmonic WAV warning tone synthesizer
        └── runtime.py                  # Checkpoint loader, rolling 20-frame buffer & inference helpers
```
