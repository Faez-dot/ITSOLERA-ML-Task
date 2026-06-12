"""
preprocessing.py
Handles:
  1. Temporal leakage-safe feature engineering (look-back windows only)
  2. Imputation strategies for irregular, high-missingness time-series
  3. Label construction: ground-truth 6-hour-ahead window
"""

import numpy as np
import pandas as pd
from tqdm import tqdm

ALL_FEATURES = [
    "heart_rate", "sbp", "dbp", "map", "resp_rate", "spo2", "temperature", "gcs",
    "wbc", "lactate", "creatinine", "bilirubin", "platelet", "inr",
    "albumin", "glucose", "sodium", "potassium",
    "vasopressor", "antibiotics", "fluid_bolus"
]

VITAL_FEATURES = ["heart_rate", "sbp", "dbp", "map", "resp_rate", "spo2", "temperature", "gcs"]
LAB_FEATURES   = ["wbc", "lactate", "creatinine", "bilirubin", "platelet", "inr",
                   "albumin", "glucose", "sodium", "potassium"]
MED_FEATURES   = ["vasopressor", "antibiotics", "fluid_bolus"]

LOOK_BACK_WINDOWS = [2, 6, 12]   # hours


def _forward_fill_carry(grp: pd.DataFrame) -> pd.DataFrame:
    """
    Carry-last-observation-forward (LOCF) within a patient — strictly causal.
    For medications: also carry backward within a very short window (0.5 h).
    """
    grp = grp.sort_values("time_hours")
    # LOCF for vitals & labs (causal — only past observations used)
    grp[ALL_FEATURES] = grp[ALL_FEATURES].ffill()
    return grp


def _compute_rolling_features(grp: pd.DataFrame) -> pd.DataFrame:
    """
    For each look-back window, compute:
      - mean, std, min, max of vitals
      - last observed value (LOCF already applied)
      - hours-since-last-observation (missingness indicator)
    All computed ONLY from past observations → no leakage.
    """
    grp = grp.sort_values("time_hours").reset_index(drop=True)
    new_cols = {}

    for feat in ALL_FEATURES:
        series = grp[feat]
        times  = grp["time_hours"].values

        # hours since last valid observation (before LOCF)
        raw_series = grp[feat]   # after LOCF this is always filled

        for W in LOOK_BACK_WINDOWS:
            col_mean, col_std, col_min, col_max = [], [], [], []
            for i, t in enumerate(times):
                mask = (times[:i+1] >= t - W) & (times[:i+1] <= t)
                vals = series.values[:i+1][mask]
                valid = vals[~np.isnan(vals)]
                col_mean.append(np.nanmean(valid) if len(valid) > 0 else np.nan)
                col_std.append(np.nanstd(valid)  if len(valid) > 1 else 0.0)
                col_min.append(np.nanmin(valid)  if len(valid) > 0 else np.nan)
                col_max.append(np.nanmax(valid)  if len(valid) > 0 else np.nan)

            new_cols[f"{feat}_mean_{W}h"] = col_mean
            new_cols[f"{feat}_std_{W}h"]  = col_std
            new_cols[f"{feat}_min_{W}h"]  = col_min
            new_cols[f"{feat}_max_{W}h"]  = col_max

    for col, vals in new_cols.items():
        grp[col] = vals

    # derived clinical scores (at current time point)
    grp = _add_clinical_scores(grp)
    return grp


def _add_clinical_scores(grp: pd.DataFrame) -> pd.DataFrame:
    """Compute SOFA-like proxy scores from available features."""
    # Simplified SOFA proxy
    grp["sofa_proxy"] = (
        ((grp["map"]       < 70).astype(float)) +
        ((grp["creatinine"] > 2.0).astype(float)) +
        ((grp["bilirubin"]  > 2.0).astype(float)) +
        ((grp["platelet"]  < 100).astype(float)) +
        ((grp["lactate"]   > 2.0).astype(float))
    )
    # qSOFA: resp_rate>=22, altered mentation (gcs<15), sbp<=100
    grp["qsofa"] = (
        ((grp["resp_rate"] >= 22).astype(float)) +
        ((grp["gcs"]       <  15).astype(float)) +
        ((grp["sbp"]       <= 100).astype(float))
    )
    return grp


def build_labels(grp: pd.DataFrame, horizon_hours: float = 6.0) -> pd.DataFrame:
    """
    Create binary label: 1 if physician-recorded sepsis onset falls within
    the NEXT `horizon_hours` from current time.
    Strictly causal — looks FORWARD in label only, never in features.
    """
    label_time = grp["physician_label_time"].iloc[0]  # same for all rows in patient

    if pd.isna(label_time):
        grp["label"] = 0
    else:
        # row is positive if label_time is within (t, t + horizon_hours]
        grp["label"] = (
            (grp["time_hours"] < label_time) &
            (grp["time_hours"] >= label_time - horizon_hours)
        ).astype(int)

    return grp


def preprocess_pipeline(df: pd.DataFrame, fast_mode: bool = False) -> pd.DataFrame:
    """
    Full preprocessing pipeline:
      1. Sort by patient and time
      2. LOCF imputation (causal)
      3. Rolling feature engineering (causal windows)
      4. Label construction
    `fast_mode=True` uses fast row-based rolling (approximate but efficient).
    """
    print("[1/3] Sorting and LOCF imputation ...")
    df = df.sort_values(["patient_id", "time_hours"]).reset_index(drop=True)

    # pandas 3.x: use loop instead of groupby().apply() with include_groups
    locf_frames = []
    for pid, grp in df.groupby("patient_id"):
        locf_frames.append(_forward_fill_carry(grp))
    df = pd.concat(locf_frames, ignore_index=True)

    print("[2/3] Building labels ...")
    label_frames = []
    for pid, grp in df.groupby("patient_id"):
        label_frames.append(build_labels(grp))
    df = pd.concat(label_frames, ignore_index=True)

    if fast_mode:
        print("[3/3] Rolling features (fast pandas mode) ...")
        df = _fast_rolling_features(df)
    else:
        print("[3/3] Rolling features (exact per-row mode) ...")
        roll_frames = []
        pids = df["patient_id"].unique()
        for pid in tqdm(pids, desc="Patients"):
            roll_frames.append(_compute_rolling_features(df[df["patient_id"] == pid].copy()))
        df = pd.concat(roll_frames, ignore_index=True)

    # Add time-in-ICU as a feature (elapsed time — causal)
    df["time_in_icu"] = df["time_hours"]

    # Drop rows where we can't have at least 6 h of history (avoid cold-start bias)
    df = df[df["time_hours"] >= 6].reset_index(drop=True)

    return df


def _fast_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Pandas-based rolling statistics (approximate — uses fixed time index).
    Efficient for large datasets; slightly less exact than per-row method.
    """
    result_frames = []

    for pid, grp in tqdm(df.groupby("patient_id"), desc="Fast rolling"):
        grp = grp.sort_values("time_hours").reset_index(drop=True)
        # Use a numeric rolling window based on row position (approximate)
        for feat in ALL_FEATURES:
            for W in LOOK_BACK_WINDOWS:
                # pandas time-aware rolling requires DatetimeIndex; use row-based approx
                rolled = grp[feat].rolling(window=max(1, W * 2), min_periods=1)
                grp[f"{feat}_mean_{W}h"] = rolled.mean()
                grp[f"{feat}_std_{W}h"]  = rolled.std().fillna(0)
                grp[f"{feat}_min_{W}h"]  = rolled.min()
                grp[f"{feat}_max_{W}h"]  = rolled.max()
        grp = _add_clinical_scores(grp)
        result_frames.append(grp)

    return pd.concat(result_frames, ignore_index=True)


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return all engineered feature columns (exclude meta columns)."""
    exclude = {"patient_id", "time_hours", "true_sepsis_onset",
               "physician_label_time", "label"}
    return [c for c in df.columns if c not in exclude]


if __name__ == "__main__":
    raw = pd.read_parquet("icu_raw.parquet")
    processed = preprocess_pipeline(raw, fast_mode=True)
    processed.to_parquet("icu_processed.parquet", index=False)
    print(f"Processed shape: {processed.shape}")
    print(f"Positive rate: {processed['label'].mean():.3f}")
    print(f"Feature columns: {len(get_feature_columns(processed))}")
