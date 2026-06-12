"""
data_generator.py
Generates a realistic synthetic ICU dataset:
  - Irregular observation timestamps per patient
  - Up to 60% missing values per feature
  - Noisy sepsis labels (late / inconsistent physician recording)
"""

import numpy as np
import pandas as pd
from tqdm import tqdm

np.random.seed(42)

# ── Feature definitions ───────────────────────────────────────────────────────
VITAL_FEATURES = [
    "heart_rate", "sbp", "dbp", "map", "resp_rate",
    "spo2", "temperature", "gcs"
]
LAB_FEATURES = [
    "wbc", "lactate", "creatinine", "bilirubin",
    "platelet", "inr", "albumin", "glucose", "sodium", "potassium"
]
MED_FEATURES = ["vasopressor", "antibiotics", "fluid_bolus"]
ALL_FEATURES = VITAL_FEATURES + LAB_FEATURES + MED_FEATURES

# Normal ranges (mean, std) for each feature
NORMAL_RANGES = {
    "heart_rate":   (80,  15),  "sbp":         (120, 20),
    "dbp":          (75,  12),  "map":          (90,  15),
    "resp_rate":    (16,   4),  "spo2":         (97,   2),
    "temperature":  (37,   0.5),"gcs":          (14,   1),
    "wbc":          (8,    3),  "lactate":      (1.2,  0.5),
    "creatinine":   (1.0,  0.3),"bilirubin":    (0.8,  0.4),
    "platelet":     (220,  70), "inr":          (1.1,  0.2),
    "albumin":      (3.8,  0.5),"glucose":      (110,  25),
    "sodium":       (139,  4),  "potassium":    (4.0,  0.5),
    "vasopressor":  (0,    1),  "antibiotics":  (0,    1),
    "fluid_bolus":  (0,    1),
}

# Septic derangements applied when patient is septic
SEPTIC_SHIFT = {
    "heart_rate":   +25,  "sbp":        -30,
    "dbp":          -15,  "map":        -20,
    "resp_rate":    +8,   "spo2":       -4,
    "temperature":  +1.2, "gcs":        -2,
    "wbc":          +8,   "lactate":    +2.5,
    "creatinine":   +0.8, "bilirubin":  +1.2,
    "platelet":     -80,  "inr":        +0.5,
    "albumin":      -0.8, "glucose":    +40,
    "sodium":       -4,   "potassium":  +0.8,
}

MISSINGNESS_RATE = {
    **{f: 0.15 for f in VITAL_FEATURES},   # vitals: lower missingness
    **{f: 0.50 for f in LAB_FEATURES},     # labs: high missingness
    **{f: 0.25 for f in MED_FEATURES},
}


def _generate_patient(pid: int, icu_hours: int = 72) -> pd.DataFrame:
    """Generate one patient's irregular time-series."""
    is_septic = np.random.random() < 0.30           # 30% sepsis prevalence
    true_onset = None
    if is_septic:
        # True onset somewhere between hour 6 and icu_hours-12
        true_onset = np.random.uniform(6, max(7, icu_hours - 12))

    # Irregular obs: vitals ~ every 1-2 h, labs ~ every 6-12 h
    vital_times = sorted(np.cumsum(np.random.exponential(1.5, icu_hours // 2)))
    vital_times = [t for t in vital_times if t <= icu_hours]

    lab_times   = sorted(np.cumsum(np.random.exponential(8,  icu_hours // 8 + 1)))
    lab_times   = [t for t in lab_times if t <= icu_hours]

    all_times = sorted(set([round(t, 2) for t in vital_times + lab_times]))

    rows = []
    for t in all_times:
        row = {"patient_id": pid, "time_hours": t}
        septic_now = is_septic and t >= true_onset

        # ── sample features ──
        for feat in VITAL_FEATURES:
            if t not in vital_times:
                row[feat] = np.nan
                continue
            mu, sd = NORMAL_RANGES[feat]
            shift  = SEPTIC_SHIFT.get(feat, 0) if septic_now else 0
            val    = np.random.normal(mu + shift, sd)
            # apply missingness
            if np.random.random() < MISSINGNESS_RATE[feat]:
                val = np.nan
            row[feat] = val

        for feat in LAB_FEATURES:
            if t not in lab_times:
                row[feat] = np.nan
                continue
            mu, sd = NORMAL_RANGES[feat]
            shift  = SEPTIC_SHIFT.get(feat, 0) if septic_now else 0
            val    = np.random.normal(mu + shift, sd)
            if np.random.random() < MISSINGNESS_RATE[feat]:
                val = np.nan
            row[feat] = val

        for feat in MED_FEATURES:
            mu, sd = NORMAL_RANGES[feat]
            # medications more likely when septic
            prob = 0.6 if septic_now else 0.05
            val  = float(np.random.random() < prob)
            if np.random.random() < MISSINGNESS_RATE[feat]:
                val = np.nan
            row[feat] = val

        row["true_sepsis_onset"] = true_onset if is_septic else np.nan
        rows.append(row)

    df = pd.DataFrame(rows)

    # ── add NOISY physician label ─────────────────────────────────────────
    # Physician records diagnosis late (0-8 h after true onset) or may miss
    if is_septic:
        noise_delay = np.random.uniform(0, 8)           # late recording
        missed      = np.random.random() < 0.10         # 10% missed entirely
        if missed:
            df["physician_label_time"] = np.nan
        else:
            df["physician_label_time"] = true_onset + noise_delay
    else:
        # 5% false positive labels
        if np.random.random() < 0.05:
            df["physician_label_time"] = np.random.uniform(10, icu_hours)
        else:
            df["physician_label_time"] = np.nan

    return df


def generate_dataset(n_patients: int = 2000, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)
    frames = []
    for pid in tqdm(range(n_patients), desc="Generating patients"):
        icu_hours = int(np.random.uniform(24, 120))
        frames.append(_generate_patient(pid, icu_hours))
    df = pd.concat(frames, ignore_index=True)
    return df


if __name__ == "__main__":
    df = generate_dataset(500)
    df.to_parquet("icu_raw.parquet", index=False)
    print(f"Generated {df['patient_id'].nunique()} patients, {len(df)} rows")
    print(df.head())
