"""
main.py
Orchestrates the full sepsis-prediction pipeline end-to-end:
  1. Data generation
  2. Preprocessing (imputation + temporal feature engineering)
  3. Label noise detection & mitigation
  4. Temporal-safe model training
  5. Calibration & threshold selection
  6. Final report
"""

import os
import time
import numpy as np
import pandas as pd
import joblib
import warnings
warnings.filterwarnings("ignore")

from data_generator     import generate_dataset
from preprocessing      import preprocess_pipeline, get_feature_columns
from label_noise        import run_label_noise_pipeline
from model_training     import run_training
from calibration_threshold import run_calibration_pipeline


def print_banner(text: str):
    line = "=" * 60
    print(f"\n{line}\n  {text}\n{line}")


def main(n_patients: int = 1000, fast_mode: bool = True):
    t0 = time.time()

    # ── 1. Generate / load data ──────────────────────────────────────────────
    print_banner("STEP 1 — Data Generation")
    raw_path = "icu_raw.parquet"
    if os.path.exists(raw_path):
        print(f"  Loading cached raw data from {raw_path}")
        df_raw = pd.read_parquet(raw_path)
    else:
        df_raw = generate_dataset(n_patients=n_patients, seed=42)
        df_raw.to_parquet(raw_path, index=False)
    print(f"  Raw data: {df_raw['patient_id'].nunique():,} patients, "
          f"{len(df_raw):,} rows")

    # ── 2. Preprocessing ─────────────────────────────────────────────────────
    print_banner("STEP 2 — Preprocessing")
    proc_path = "icu_processed.parquet"
    if os.path.exists(proc_path):
        print(f"  Loading cached processed data from {proc_path}")
        df = pd.read_parquet(proc_path)
    else:
        df = preprocess_pipeline(df_raw, fast_mode=fast_mode)
        df.to_parquet(proc_path, index=False)

    feature_cols = get_feature_columns(df)
    print(f"  Processed: {len(df):,} rows, {len(feature_cols)} features")
    print(f"  Label positive rate: {df['label'].mean():.3f}")

    # Missingness report
    miss = df[feature_cols].isna().mean()
    print(f"  Features with >40% missing: "
          f"{(miss > 0.40).sum()} / {len(feature_cols)}")

    # ── 3. Label Noise ───────────────────────────────────────────────────────
    print_banner("STEP 3 — Label Noise Detection & Mitigation")
    X_all = df[feature_cols].values
    y_all = df["label"].values

    noise_artifacts = run_label_noise_pipeline(X_all, y_all)

    noisy_pct = (~noise_artifacts["clean_mask"]).mean() * 100
    print(f"  Estimated label noise: {noisy_pct:.1f}% of samples")

    # ── 4. Model Training ────────────────────────────────────────────────────
    print_banner("STEP 4 — Temporal-Safe Model Training")
    training_results = run_training(df, feature_cols, noise_artifacts)

    # ── 5. Calibration & Threshold ───────────────────────────────────────────
    print_banner("STEP 5 — Calibration & Threshold Selection")
    calib_results = run_calibration_pipeline(training_results)

    # ── 6. Save artifacts ────────────────────────────────────────────────────
    print_banner("STEP 6 — Saving Artifacts")
    training_results["lgbm_model"].save_model("model_lgbm.txt")
    training_results["xgb_model"].save_model("model_xgb.ubj")
    joblib.dump(calib_results["calibrator"],  "calibrator.pkl")
    joblib.dump(
        {
            "thresh_fb2":    calib_results["thresh_fb2"],
            "thresh_youden": calib_results["thresh_youden"],
            "feature_cols":  feature_cols,
            "medians":       training_results["medians"],
        },
        "pipeline_config.pkl"
    )
    print("  Saved: model_lgbm.txt, model_xgb.ubj, calibrator.pkl, "
          "pipeline_config.pkl")
    print("  Saved: calibration_curve.png, roc_pr_curve.png, "
          "confusion_matrix_f2.png, confusion_matrix_youden.png")

    # ── 7. Final summary ─────────────────────────────────────────────────────
    elapsed = time.time() - t0
    print_banner("PIPELINE COMPLETE")

    m  = calib_results["metrics_fb2"]
    lines = [
        "+---------------------------------------------+",
        "| Sepsis Onset Prediction  (6h ahead)         |",
        "+---------------------------------------------+",
        "|  Model        : LightGBM + XGBoost Ensemble |",
        "|  Calibration  : Isotonic Regression          |",
        f"|  Threshold    : F2-optimal ({m['threshold']:.3f})            |",
        "+---------------------------------------------+",
        f"|  AUROC        : {m['AUROC']:.4f}                       |",
        f"|  AUPRC        : {m['AUPRC']:.4f}                       |",
        f"|  Sensitivity  : {m['sensitivity']:.4f}                       |",
        f"|  Specificity  : {m['specificity']:.4f}                       |",
        f"|  PPV          : {m['PPV']:.4f}                       |",
        f"|  F1           : {m['F1']:.4f}                       |",
        f"|  Brier Score  : {m['Brier']:.4f}                       |",
        f"|  ECE (after)  : {calib_results['ece_after']:.4f}                       |",
        "+---------------------------------------------+",
        f"|  Label noise  : {noisy_pct:.1f}% flagged & down-weighted    |",
        f"|  Runtime      : {elapsed:.1f}s                           |",
        "+---------------------------------------------+",
    ]
    print()
    for ln in lines:
        print("  " + ln)
    print()

    return training_results, calib_results


if __name__ == "__main__":
    main(n_patients=1000, fast_mode=True)
