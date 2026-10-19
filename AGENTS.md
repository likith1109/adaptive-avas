# AGENTS.md — Adaptive AVAS Project Rules

## Project
AI-based adaptive Acoustic Vehicle Alerting System (AVAS) for EVs — ANN course project.

## Stack
Python 3.13, PyTorch, NumPy, Pandas, scikit-learn, matplotlib, Streamlit

## Conventions
- Modular code in src/, notebooks only for analysis, configs in config.yaml
- Fixed random seeds (see config.yaml), reproducible training
- Save trained models to models/, save plots to reports/figures/
- Comment code so a student can explain it in a viva
- Never fabricate results; only report metrics from actual runs
- Read config.yaml for simulation and training parameters instead of hardcoding values
