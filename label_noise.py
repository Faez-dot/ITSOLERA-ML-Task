"""
label_noise.py
Label noise detection and mitigation:
  1. Confident Learning (cross-val predicted probs vs noisy labels)
  2. Label smoothing for boundary cases
  3. Sample weighting to down-weight likely noisy samples
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


def compute_oof_probabilities(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42
) -> np.ndarray:
    """
    Compute out-of-fold predicted probabilities using a fast logistic regression.
    These OOF probs are used to detect noisy labels without leakage.
    """
    oof_probs = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scaler = StandardScaler()

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr        = y[tr_idx]

        X_tr = scaler.fit_transform(np.nan_to_num(X_tr, nan=0.0))
        X_va = scaler.transform(np.nan_to_num(X_va, nan=0.0))

        clf = LogisticRegression(
            max_iter=500, C=1.0, class_weight="balanced", random_state=seed
        )
        clf.fit(X_tr, y_tr)
        oof_probs[va_idx] = clf.predict_proba(X_va)[:, 1]

    auc = roc_auc_score(y, oof_probs)
    print(f"  OOF AUC (logistic, label noise detection): {auc:.4f}")
    return oof_probs


def confident_learning_mask(
    y_noisy: np.ndarray,
    oof_probs: np.ndarray,
    threshold_low: float  = 0.15,
    threshold_high: float = 0.85
) -> np.ndarray:
    """
    Identify potentially mislabelled samples using Confident Learning logic:
      - y=0 but model is very confident it is positive  → likely false negative
      - y=1 but model is very confident it is negative  → likely false positive

    Returns a boolean mask: True = sample is CLEAN (keep with full weight).
    """
    likely_fp = (y_noisy == 1) & (oof_probs < threshold_low)   # labelled +, looks –
    likely_fn = (y_noisy == 0) & (oof_probs > threshold_high)  # labelled –, looks +

    noisy_mask = likely_fp | likely_fn
    clean_mask = ~noisy_mask

    n_noisy = noisy_mask.sum()
    print(f"  Confident Learning: {n_noisy} suspicious samples detected "
          f"({n_noisy/len(y_noisy)*100:.1f}%)")
    print(f"    Likely false positives: {likely_fp.sum()}")
    print(f"    Likely false negatives: {likely_fn.sum()}")
    return clean_mask


def build_sample_weights(
    y_noisy: np.ndarray,
    oof_probs: np.ndarray,
    clean_mask: np.ndarray,
    noise_weight: float = 0.20
) -> np.ndarray:
    """
    Assign sample weights:
      - Clean samples → weight 1.0
      - Suspicious noisy samples → down-weight to `noise_weight`
    Additional class-imbalance correction applied on top.
    """
    weights = np.where(clean_mask, 1.0, noise_weight)

    # Class imbalance correction
    pos_rate = y_noisy.mean()
    neg_rate = 1.0 - pos_rate
    class_weight = np.where(y_noisy == 1, neg_rate / pos_rate, 1.0)
    weights = weights * class_weight

    # Normalise to mean=1
    weights = weights / weights.mean()
    return weights


def label_smooth_boundary(
    y_noisy: np.ndarray,
    oof_probs: np.ndarray,
    uncertainty_band: float = 0.15,
    alpha: float = 0.10
) -> np.ndarray:
    """
    Soft label smoothing for samples in the uncertainty band [0.5-band, 0.5+band].
    Returns soft labels (floats) that can be used with `sample_weight` in XGBoost.
    """
    y_soft = y_noisy.astype(float).copy()
    uncertain = np.abs(oof_probs - 0.5) < uncertainty_band
    # blend original label toward 0.5
    y_soft[uncertain] = (1 - alpha) * y_noisy[uncertain] + alpha * 0.5
    print(f"  Label smoothing applied to {uncertain.sum()} boundary samples.")
    return y_soft


def run_label_noise_pipeline(
    X: np.ndarray,
    y: np.ndarray,
) -> dict:
    """
    Full label-noise pipeline. Returns a dict with:
      - oof_probs    : out-of-fold probability estimates
      - clean_mask   : boolean array, True = likely clean
      - sample_weights: per-sample training weights
      - y_soft       : soft labels after boundary smoothing
    """
    print("\n[Label Noise Detection]")
    oof_probs      = compute_oof_probabilities(X, y)
    clean_mask     = confident_learning_mask(y, oof_probs)
    sample_weights = build_sample_weights(y, oof_probs, clean_mask)
    y_soft         = label_smooth_boundary(y, oof_probs)

    return {
        "oof_probs":      oof_probs,
        "clean_mask":     clean_mask,
        "sample_weights": sample_weights,
        "y_soft":         y_soft,
    }


if __name__ == "__main__":
    # Quick smoke test
    np.random.seed(0)
    X_dummy = np.random.randn(1000, 20)
    y_dummy = (np.random.randn(1000) > 0.5).astype(int)
    # inject 10% random label flips
    flip_idx = np.random.choice(1000, 100, replace=False)
    y_noisy  = y_dummy.copy()
    y_noisy[flip_idx] = 1 - y_noisy[flip_idx]

    result = run_label_noise_pipeline(X_dummy, y_noisy)
    print("Sample weights range:", result["sample_weights"].min(),
          "-", result["sample_weights"].max())
