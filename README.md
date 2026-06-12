# Sepsis Onset Prediction Under Label Noise

This repository contains an end-to-end machine learning pipeline to predict sepsis onset 6 hours before clinical diagnosis using irregular, high-missingness ICU patient stays while mitigating label noise and preventing temporal data leakage.

## Project Overview

Sepsis is a major cause of mortality in ICUs. Early intervention is critical. However, clinical datasets suffer from irregular time-series, high missingness (up to 60%), and noisy labels (physicians logging diagnosis hours late). This project implements:
1. **LOCF & Causal Aggregation:** Imputation and feature engineering with lookback windows to prevent temporal data leakage.
2. **Grouped Temporal Split:** Splitting train/validation/test sets strictly by patient admission order to avoid leakage from the future.
3. **Confident Learning:** Out-of-fold label noise identification, down-weighting noisy samples, and boundary label smoothing.
4. **Calibrated Ensemble:** LightGBM + XGBoost ensemble calibrated using Isotonic Regression.
5. **Clinical Threshold Optimization:** Optimization of decision thresholds prioritizing sensitivity (maximizing $F_2$ score).

---

## File Structure

- `main.py`: Orchestrator and entry point for the entire pipeline. Runs data generation, preprocessing, label noise mitigation, model training, calibration, and output logging.
- `data_generator.py`: Generates realistic, synthetic ICU patient records with high missingness and late/missed sepsis labels.
- `preprocessing.py`: Implements temporal leakage-safe imputation (LOCF), rolling feature aggregations (2h, 6h, 12h), and SOFA/qSOFA risk scoring.
- `label_noise.py`: Computes out-of-fold probabilities, applies Confident Learning to flag suspicious labels, and outputs adjusted sample weights and soft labels.
- `model_training.py`: Handles temporal group-wise validation splits and trains the LightGBM & XGBoost ensemble.
- `calibration_threshold.py`: Calibrates probability estimates via Isotonic Regression, selects F2-optimal and Youden thresholds, and plots final evaluation metrics.
- `methodology_report.txt`: A detailed textual methodology report outlining every step of the project.

---

## Installation

Ensure you have Python 3.8+ installed. You can install all dependencies via pip:

```bash
pip install numpy pandas scikit-learn lightgbm xgboost joblib matplotlib tqdm pyarrow parquet
```

---

## How to Run

To run the complete pipeline from scratch, execute:

```bash
python main.py
```

This script will:
1. Load or generate a dataset of 1,000 patients (`icu_raw.parquet`).
2. Run causal preprocessing and save the feature-engineered dataset (`icu_processed.parquet`).
3. Run out-of-fold training for label noise detection.
4. Train the ensemble on clean & down-weighted instances.
5. Perform probability calibration and threshold optimization on the validation set.
6. Evaluate results on the test set.
7. Save the trained models, configuration artifacts, and performance plots.

---

## Outputs & Artifacts

After running the pipeline, the following files will be saved in the root directory:

### Models & Configurations
- `model_lgbm.txt`: Trained LightGBM booster.
- `model_xgb.ubj`: Trained XGBoost booster.
- `calibrator.pkl`: Isotonic Regression calibration model.
- `imputer.pkl`: Median imputer baseline statistics from the training set.
- `pipeline_config.pkl`: Decision thresholds and feature names.

### Visualizations
- `calibration_curve.png`: Shows raw vs. calibrated probabilities alongside Expected Calibration Error (ECE) and score distributions.
- `roc_pr_curve.png`: Receiver Operating Characteristic (ROC) and Precision-Recall (PR) curves.
- `confusion_matrix_f2.png`: Heatmap showing actual vs. predicted sepsis cases at the F2-optimal threshold.
- `confusion_matrix_youden.png`: Heatmap showing actual vs. predicted sepsis cases at Youden's J threshold.
