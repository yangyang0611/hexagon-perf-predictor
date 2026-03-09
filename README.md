# hexagon-perf-predictor

A data-driven NPU performance model that predicts per-layer compute cycles on Qualcomm Snapdragon devices — without running on the target device.

## Motivation

Qualcomm's chip design teams need to evaluate new SoC architectures before tape-out. Running full RTL simulation for every candidate design is prohibitively slow. This project demonstrates a data-driven approach: **train on profiling data from existing Snapdragon generations, predict performance on a newer device**.

This mirrors the core challenge in AI Systems Architecture: building fast, accurate performance models that generalize across hardware generations.

## Approach

```
Multiple neural networks (MobileNetV2, EfficientNet, ResNet50, YOLOv8n)
    ↓ Profile on Snapdragon Gen 1 + Gen 2 via Qualcomm AI Hub
Collect per-layer: op_type, input_shape, FLOPs, compute_cycles
    ↓ Feature engineering grounded in Roofline Model theory
Train XGBoost regressor
    ↓ Evaluate on Snapdragon Gen 3 (Samsung Galaxy S24)
Cross-device MAPE: TBD
```

## Key Features

- **Hardware-aware feature engineering**: arithmetic intensity, memory access patterns, op type — grounded in Roofline Model theory
- **Cross-device generalization**: train on older generations, predict newer ones
- **Real hardware data**: all profiles collected on actual Snapdragon silicon via Qualcomm AI Hub

## Repository Structure

```
hexagon-perf-predictor/
├── data/
│   ├── collect_profiles.py     # Batch profile job submission to AI Hub
│   └── raw/                    # Raw profile JSONs (gitignored)
├── analysis/
│   ├── 01_eda_roofline.py      # Exploratory analysis + Roofline visualization
│   ├── 02_feature_engineering.py
│   └── 03_model_training.py
├── src/
│   ├── feature_engineering.py  # Hardware-aware feature extraction
│   └── predictor.py            # Inference API
└── results/                    # Roofline plots, model comparison charts
```

## Results

*(To be updated after data collection)*

| Model | Train Devices | Test Device | MAPE |
|-------|--------------|-------------|------|
| Ridge Regression | - | - | - |
| Random Forest | - | - | - |
| XGBoost | - | - | - |

## Related Work

This project is part of a broader ML training orchestration platform:
[preprocessing-gui](https://github.com/yangyang0611/preprocessing_gui) — No-code ML training pipeline with Docker-based job scheduling and GPU resource management.

## Setup

```bash
pip install qai-hub numpy pandas scikit-learn xgboost matplotlib
qai-hub configure --api_token YOUR_TOKEN
```
