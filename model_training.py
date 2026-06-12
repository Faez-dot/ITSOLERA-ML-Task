"""
model_training.py
Temporal-safe cross-validation + model training:
  - PatientGroupTimeSeriesSplit: groups by patient, ordered by admission time
  - LightGBM + XGBoost ensemble with noise-aware sample weights
  - No leakage: train on past patients, validate on future patients
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
import lightgbm as lgb
import xgboost as xgb
import joblib
import warnings
warnings.filterwarnings("ignore")


# ── Temporal Group Split ──────────────────────────────────────────────────────

def temporal_patient_split(
    df: pd.DataFrame,
    test_frac: float = 0.20,
    val_frac:  float = 0.15
):
    """
    Split patients into train / val / test by FIRST admission time.
    Ensures all rows of a patient stay in the same split → no leakage.
    """
    patient_min_time = (
        df.groupby("patient_id")["time_hours"].min()
        .reset_index()
        .sort_values("time_hours")
    )
    n_patients = len(patient_min_time)
    n_test  = int(n_patients * test_frac)
    n_val   = int(n_patients * val_frac)
    n_train = n_patients - n_test - n_val

    train_pids = set(patient_min_time["patient_id"].iloc[:n_train])
    val_pids   = set(patient_min_time["patient_id"].iloc[n_train:n_train + n_val])
    test_pids  = set(patient_min_time["patient_id"].iloc[n_train + n_val:])

    train_mask = df["patient_id"].isin(train_pids)
    val_mask   = df["patient_id"].isin(val_pids)
    test_mask  = df["patient_id"].isin(test_pids)

    print(f"  Train patients: {len(train_pids):,}  rows: {train_mask.sum():,}")
    print(f"  Val   patients: {len(val_pids):,}  rows: {val_mask.sum():,}")
    print(f"  Test  patients: {len(test_pids):,}  rows: {test_mask.sum():,}")
    return train_mask, val_mask, test_mask


# ── Imputation (fit on train only) ───────────────────────────────────────────

def fit_imputer(X_train: np.ndarray) -> np.ndarray:
    """Compute column medians on training data only."""
    medians = np.nanmedian(X_train, axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    return medians


def apply_imputer(X: np.ndarray, medians: np.ndarray) -> np.ndarray:
    X_imp = X.copy()
    nan_mask = np.isnan(X_imp)
    X_imp[nan_mask] = np.take(medians, np.where(nan_mask)[1])
    return X_imp


# ── LightGBM ─────────────────────────────────────────────────────────────────

def train_lgbm(
    X_train, y_train, X_val, y_val,
    sample_weights=None, seed=42
) -> lgb.Booster:
    dtrain = lgb.Dataset(
        X_train, label=y_train,
        weight=sample_weights
    )
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)

    params = {
        "objective":        "binary",
        "metric":           ["binary_logloss", "auc"],
        "boosting_type":    "gbdt",
        "num_leaves":       63,
        "max_depth":        -1,
        "learning_rate":    0.05,
        "n_estimators":     1000,
        "min_child_samples": 30,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq":     5,
        "lambda_l1":        0.1,
        "lambda_l2":        0.1,
        "scale_pos_weight": (y_train == 0).sum() / max((y_train == 1).sum(), 1),
        "verbose":          -1,
        "seed":             seed,
    }

    callbacks = [
        lgb.early_stopping(stopping_rounds=50, verbose=False),
        lgb.log_evaluation(period=100),
    ]
    model = lgb.train(
        params, dtrain,
        num_boost_round=1000,
        valid_sets=[dval],
        callbacks=callbacks,
    )
    return model


# ── XGBoost ──────────────────────────────────────────────────────────────────

def train_xgb(
    X_train, y_train, X_val, y_val,
    sample_weights=None, seed=42
) -> xgb.Booster:
    pos = (y_train == 1).sum()
    neg = (y_train == 0).sum()

    dtrain = xgb.DMatrix(X_train, label=y_train, weight=sample_weights)
    dval   = xgb.DMatrix(X_val,   label=y_val)

    params = {
        "objective":        "binary:logistic",
        "eval_metric":      ["logloss", "auc"],
        "eta":              0.05,
        "max_depth":        6,
        "min_child_weight": 30,
        "subsample":        0.8,
        "colsample_bytree": 0.8,
        "gamma":            0.1,
        "reg_alpha":        0.1,
        "reg_lambda":       1.0,
        "scale_pos_weight": neg / max(pos, 1),
        "seed":             seed,
        "verbosity":        0,
    }

    evals_result = {}
    model = xgb.train(
        params, dtrain,
        num_boost_round=1000,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=50,
        evals_result=evals_result,
        verbose_eval=100,
    )
    return model


# ── Training pipeline ────────────────────────────────────────────────────────

def run_training(
    df: pd.DataFrame,
    feature_cols: list,
    noise_artifacts: dict,
) -> dict:
    """
    Full temporal-safe training run.
    Returns trained models, scalers, and imputation medians.
    """
    print("\n[Temporal Split]")
    train_mask, val_mask, test_mask = temporal_patient_split(df)

    X       = df[feature_cols].values
    y_noisy = df["label"].values
    y_soft  = noise_artifacts["y_soft"]
    sw      = noise_artifacts["sample_weights"]

    X_train = X[train_mask];  y_train = y_noisy[train_mask]
    X_val   = X[val_mask];    y_val   = y_noisy[val_mask]
    X_test  = X[test_mask];   y_test  = y_noisy[test_mask]

    sw_train = sw[train_mask]
    y_soft_train = y_soft[train_mask]

    # Impute (fit on train only)
    medians = fit_imputer(X_train)
    X_train = apply_imputer(X_train, medians)
    X_val   = apply_imputer(X_val,   medians)
    X_test  = apply_imputer(X_test,  medians)

    print("\n[Training LightGBM]")
    lgbm_model = train_lgbm(X_train, y_soft_train, X_val, y_val, sw_train)

    print("\n[Training XGBoost]")
    xgb_model  = train_xgb(X_train,  y_soft_train, X_val, y_val, sw_train)

    # Val predictions
    lgbm_val_probs = lgbm_model.predict(X_val)
    xgb_val_probs  = xgb_model.predict(xgb.DMatrix(X_val))
    ens_val_probs  = 0.5 * lgbm_val_probs + 0.5 * xgb_val_probs

    # Test predictions
    lgbm_test_probs = lgbm_model.predict(X_test)
    xgb_test_probs  = xgb_model.predict(xgb.DMatrix(X_test))
    ens_test_probs  = 0.5 * lgbm_test_probs + 0.5 * xgb_test_probs

    print("\n-- Validation Metrics --")
    for name, probs in [("LightGBM", lgbm_val_probs),
                        ("XGBoost",  xgb_val_probs),
                        ("Ensemble", ens_val_probs)]:
        auc  = roc_auc_score(y_val, probs)
        ap   = average_precision_score(y_val, probs)
        print(f"  {name:10s}  AUROC={auc:.4f}  AUPRC={ap:.4f}")

    print("\n-- Test Metrics --")
    for name, probs in [("LightGBM", lgbm_test_probs),
                        ("XGBoost",  xgb_test_probs),
                        ("Ensemble", ens_test_probs)]:
        auc  = roc_auc_score(y_test, probs)
        ap   = average_precision_score(y_test, probs)
        print(f"  {name:10s}  AUROC={auc:.4f}  AUPRC={ap:.4f}")

    # Save artifacts
    joblib.dump({"medians": medians, "feature_cols": feature_cols}, "imputer.pkl")

    return {
        "lgbm_model":       lgbm_model,
        "xgb_model":        xgb_model,
        "medians":          medians,
        "feature_cols":     feature_cols,
        "X_val": X_val, "y_val": y_val, "ens_val_probs": ens_val_probs,
        "X_test": X_test, "y_test": y_test, "ens_test_probs": ens_test_probs,
        "train_mask": train_mask, "val_mask": val_mask, "test_mask": test_mask,
    }
