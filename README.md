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
