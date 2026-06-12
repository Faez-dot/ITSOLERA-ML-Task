"""
calibration_threshold.py
Model calibration and optimal threshold selection:
  1. Isotonic Regression / Platt scaling calibration
  2. Precision-Recall optimal threshold (maximise F-beta)
  3. Youden's J threshold
  4. Expected Calibration Error (ECE) before/after calibration
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    roc_curve, precision_recall_curve, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss,
    confusion_matrix
)


# ── Calibration ───────────────────────────────────────────────────────────────

class IsotonicCalibrator:
    """Fits isotonic regression on val set; transforms test probabilities."""

    def __init__(self):
        self.iso = IsotonicRegression(out_of_bounds="clip")

    def fit(self, probs_val: np.ndarray, y_val: np.ndarray):
        self.iso.fit(probs_val, y_val)
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        return self.iso.predict(probs)


def expected_calibration_error(
    y_true: np.ndarray,
    probs:  np.ndarray,
    n_bins: int = 10
) -> float:
    """Compute ECE (lower = better calibrated)."""
    bins = np.linspace(0, 1, n_bins + 1)
    ece  = 0.0
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1])
        if mask.sum() == 0:
            continue
        acc  = y_true[mask].mean()
        conf = probs[mask].mean()
        ece += mask.sum() * abs(acc - conf)
    return ece / len(y_true)


# ── Threshold selection ───────────────────────────────────────────────────────

def select_threshold_f_beta(
    y_true: np.ndarray,
    probs:  np.ndarray,
    beta:   float = 2.0,
) -> float:
    """
    Select threshold maximising F-beta score.
    beta=2 prioritises recall (catching sepsis early matters more than precision).
    """
    precision, recall, thresholds = precision_recall_curve(y_true, probs)
    # avoid div-by-zero
    fb = (1 + beta**2) * precision * recall / (beta**2 * precision + recall + 1e-9)
    best_idx   = np.argmax(fb)
    best_thresh = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    best_fb     = fb[best_idx]
    print(f"  F{beta:.0f} optimal threshold: {best_thresh:.4f}  "
          f"F{beta:.0f}={best_fb:.4f}")
    return float(best_thresh)


def select_threshold_youden(
    y_true: np.ndarray,
    probs:  np.ndarray,
) -> float:
    """Select threshold maximising Youden's J = Sensitivity + Specificity - 1."""
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    j_scores = tpr - fpr
    best_idx  = np.argmax(j_scores)
    best_thresh = thresholds[best_idx]
    print(f"  Youden's J threshold:    {best_thresh:.4f}  "
          f"J={j_scores[best_idx]:.4f}")
    return float(best_thresh)


def evaluate_at_threshold(
    y_true: np.ndarray,
    probs:  np.ndarray,
    threshold: float,
    label: str = ""
) -> dict:
    preds = (probs >= threshold).astype(int)
    tp = ((preds == 1) & (y_true == 1)).sum()
    fp = ((preds == 1) & (y_true == 0)).sum()
    tn = ((preds == 0) & (y_true == 0)).sum()
    fn = ((preds == 0) & (y_true == 1)).sum()

    sensitivity = tp / (tp + fn + 1e-9)
    specificity = tn / (tn + fp + 1e-9)
    ppv         = tp / (tp + fp + 1e-9)
    npv         = tn / (tn + fn + 1e-9)
    f1          = 2 * ppv * sensitivity / (ppv + sensitivity + 1e-9)

    metrics = {
        "threshold":   threshold,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "PPV":         ppv,
        "NPV":         npv,
        "F1":          f1,
        "AUROC":       roc_auc_score(y_true, probs),
        "AUPRC":       average_precision_score(y_true, probs),
        "Brier":       brier_score_loss(y_true, probs),
    }
    hdr = f"  [{label}]" if label else " "
    print(f"{hdr} thresh={threshold:.3f} "
          f"Se={sensitivity:.3f} Sp={specificity:.3f} "
          f"PPV={ppv:.3f} F1={f1:.3f} "
          f"AUROC={metrics['AUROC']:.4f} AUPRC={metrics['AUPRC']:.4f}")
    return metrics


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true:    np.ndarray,
    probs:     np.ndarray,
    threshold: float,
    label:     str = "F2",
    save_path: str = "confusion_matrix.png"
):
    """
    Plot a styled confusion matrix heatmap for a given probability threshold.
    """
    preds = (probs >= threshold).astype(int)
    cm    = confusion_matrix(y_true, preds)

    # Percentage version
    cm_pct = cm.astype(float) / cm.sum() * 100

    bg     = "#0f1117"
    panel  = "#1a1d27"
    accent = ["#1a1d27", "#9b59b6"]  # low→high
    cmap   = LinearSegmentedColormap.from_list("purple_dark", accent, N=256)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=bg)
    fig.suptitle(
        f"Confusion Matrix  ·  Threshold={threshold:.3f}  [{label}]",
        color="#fff", fontsize=14, fontweight="bold", y=1.02
    )

    for ax_idx, (data, title) in enumerate([
        (cm,     "Counts"),
        (cm_pct, "Percentage (%)"),
    ]):
        ax = axes[ax_idx]
        ax.set_facecolor(panel)
        im = ax.imshow(data, cmap=cmap, aspect="auto")

        # Colorbar
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(colors="#ccc")
        cbar.outline.set_edgecolor("#444")

        # Cell annotations
        cell_labels = [["TN", "FP"], ["FN", "TP"]]
        for i in range(2):
            for j in range(2):
                val  = data[i, j]
                text = f"{val:.1f}%" if ax_idx == 1 else f"{int(val):,}"
                lbl  = cell_labels[i][j]
                color = "#fff" if data[i, j] < data.max() * 0.6 else "#111"
                ax.text(
                    j, i,
                    f"{lbl}\n{text}",
                    ha="center", va="center",
                    fontsize=14, fontweight="bold", color=color
                )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Predicted\nNegative", "Predicted\nPositive"],
                           color="#ccc", fontsize=10)
        ax.set_yticklabels(["Actual\nNegative", "Actual\nPositive"],
                           color="#ccc", fontsize=10, rotation=90, va="center")
        ax.set_title(title, color="#fff", fontsize=12, pad=10)
        for spine in ax.spines.values():
            spine.set_color("#444")
        ax.tick_params(colors="#ccc")

    # Metrics box
    tp = cm[1, 1]; fp = cm[0, 1]; tn = cm[0, 0]; fn = cm[1, 0]
    se  = tp / (tp + fn + 1e-9)
    sp  = tn / (tn + fp + 1e-9)
    ppv = tp / (tp + fp + 1e-9)
    npv = tn / (tn + fn + 1e-9)
    f1  = 2 * ppv * se / (ppv + se + 1e-9)
    info = (f"Se={se:.3f}   Sp={sp:.3f}\n"
            f"PPV={ppv:.3f}  NPV={npv:.3f}\n"
            f"F1={f1:.3f}")
    fig.text(
        0.5, -0.03, info,
        ha="center", va="top",
        color="#aaa", fontsize=11,
        fontfamily="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#1a1d27",
                  edgecolor="#444", alpha=0.9)
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrix saved -> {save_path}")


def plot_calibration(
    y_val:      np.ndarray,
    raw_probs:  np.ndarray,
    cal_probs:  np.ndarray,
    save_path:  str = "calibration_curve.png"
):
    """
    Enhanced calibration reliability diagram with sharpness histograms
    and ECE annotation panels.
    """
    bg    = "#0f1117"
    panel = "#1a1d27"

    fig = plt.figure(figsize=(16, 11), facecolor=bg)
    gs  = gridspec.GridSpec(
        3, 2,
        height_ratios=[3, 1.4, 1.4],
        hspace=0.55, wspace=0.35,
        figure=fig
    )

    # ── Row 0: Reliability diagram (spans both columns) ──────────────────────
    ax_cal = fig.add_subplot(gs[0, :])
    ax_cal.set_facecolor(panel)
    for spine in ax_cal.spines.values():
        spine.set_color("#444")

    for probs, label, color, marker in [
        (raw_probs, "Uncalibrated (raw)",     "#e74c3c", "s"),
        (cal_probs, "Isotonic Calibrated",    "#2ecc71", "o"),
    ]:
        frac_pos, mean_pred = calibration_curve(y_val, probs, n_bins=10)
        ece_val = expected_calibration_error(y_val, probs)
        ax_cal.plot(
            mean_pred, frac_pos,
            marker=marker, markersize=8, linewidth=2.5,
            color=color, label=f"{label}  (ECE={ece_val:.4f})"
        )
        # Fill gap to perfect calibration line
        ax_cal.fill_between(
            mean_pred, frac_pos, mean_pred,
            alpha=0.07, color=color
        )

    ax_cal.plot([0, 1], [0, 1], "--", color="#888", linewidth=1.5,
                label="Perfect Calibration")
    ax_cal.fill_between([0, 1], [0, 1], [0, 1], alpha=0.04, color="#888")
    ax_cal.set_xlim(0, 1); ax_cal.set_ylim(0, 1)
    ax_cal.set_xlabel("Mean Predicted Probability", color="#ccc", fontsize=11)
    ax_cal.set_ylabel("Fraction of Positives",      color="#ccc", fontsize=11)
    ax_cal.set_title("Reliability Diagram (Calibration Curve)",
                     color="#fff", fontsize=14, fontweight="bold", pad=12)
    ax_cal.tick_params(colors="#ccc")
    ax_cal.legend(facecolor=panel, labelcolor="#ccc", fontsize=10,
                  loc="upper left")
    ax_cal.grid(color="#333", linestyle=":", linewidth=0.7)

    # ── Row 1-2: Sharpness histograms ─────────────────────────────────────────
    hist_cfg = [
        (raw_probs, "Uncalibrated Score Distribution",  "#e74c3c", gs[1, 0]),
        (cal_probs, "Calibrated Score Distribution",    "#2ecc71", gs[1, 1]),
    ]
    for probs, title, color, gspec in hist_cfg:
        ax_h = fig.add_subplot(gspec)
        ax_h.set_facecolor(panel)
        for spine in ax_h.spines.values():
            spine.set_color("#444")
        ax_h.hist(probs[y_val == 0], bins=40, alpha=0.55,
                  color="#e74c3c", label="Negative")
        ax_h.hist(probs[y_val == 1], bins=40, alpha=0.70,
                  color=color, label="Positive")
        ax_h.set_xlabel("Probability", color="#ccc", fontsize=9)
        ax_h.set_ylabel("Count",       color="#ccc", fontsize=9)
        ax_h.set_title(title,          color="#fff", fontsize=10)
        ax_h.tick_params(colors="#ccc", labelsize=8)
        ax_h.legend(facecolor=panel, labelcolor="#ccc", fontsize=8)
        ax_h.grid(color="#333", linestyle=":", linewidth=0.5)

    # ── Row 2: ECE bar chart ───────────────────────────────────────────────────
    ax_ece = fig.add_subplot(gs[2, :])
    ax_ece.set_facecolor(panel)
    for spine in ax_ece.spines.values():
        spine.set_color("#444")

    ece_raw = expected_calibration_error(y_val, raw_probs)
    ece_cal = expected_calibration_error(y_val, cal_probs)
    bars = ax_ece.bar(
        ["Uncalibrated", "Isotonic Calibrated"],
        [ece_raw, ece_cal],
        color=["#e74c3c", "#2ecc71"],
        width=0.35, edgecolor="#444"
    )
    for bar, val in zip(bars, [ece_raw, ece_cal]):
        ax_ece.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.0005,
            f"{val:.4f}",
            ha="center", va="bottom",
            color="#fff", fontsize=11, fontweight="bold"
        )
    ax_ece.set_ylabel("ECE (lower = better)", color="#ccc", fontsize=10)
    ax_ece.set_title("Expected Calibration Error",
                     color="#fff", fontsize=12, fontweight="bold")
    ax_ece.tick_params(colors="#ccc")
    ax_ece.grid(axis="y", color="#333", linestyle=":", linewidth=0.5)
    ax_ece.set_ylim(0, max(ece_raw, ece_cal) * 1.5 + 1e-4)

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Calibration plot saved -> {save_path}")


def plot_roc_pr(
    y_test:    np.ndarray,
    probs:     np.ndarray,
    threshold: float,
    save_path: str = "roc_pr_curve.png"
):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5),
                             facecolor="#0f1117")
    for ax in axes:
        ax.set_facecolor("#1a1d27")
        for spine in ax.spines.values():
            spine.set_color("#444")

    # ROC
    ax = axes[0]
    fpr, tpr, roc_thresh = roc_curve(y_test, probs)
    auc = roc_auc_score(y_test, probs)
    ax.plot(fpr, tpr, color="#9b59b6", linewidth=2,
            label=f"AUROC = {auc:.4f}")
    ax.fill_between(fpr, tpr, alpha=0.1, color="#9b59b6")
    ax.plot([0, 1], [0, 1], "--", color="#888")
    # mark operating point
    idx = np.argmin(np.abs(roc_thresh - threshold))
    ax.scatter(fpr[idx], tpr[idx], color="#f39c12", s=100, zorder=5,
               label=f"Threshold={threshold:.3f}")
    ax.set_xlabel("FPR", color="#ccc"); ax.set_ylabel("TPR", color="#ccc")
    ax.set_title("ROC Curve", color="#fff", fontsize=13)
    ax.tick_params(colors="#ccc")
    ax.legend(facecolor="#1a1d27", labelcolor="#ccc")

    # Precision-Recall
    ax = axes[1]
    prec, rec, pr_thresh = precision_recall_curve(y_test, probs)
    ap = average_precision_score(y_test, probs)
    ax.plot(rec, prec, color="#1abc9c", linewidth=2,
            label=f"AUPRC = {ap:.4f}")
    ax.fill_between(rec, prec, alpha=0.1, color="#1abc9c")
    baseline = y_test.mean()
    ax.axhline(baseline, linestyle="--", color="#888",
               label=f"Baseline={baseline:.3f}")
    ax.set_xlabel("Recall",    color="#ccc")
    ax.set_ylabel("Precision", color="#ccc")
    ax.set_title("Precision-Recall Curve", color="#fff", fontsize=13)
    ax.tick_params(colors="#ccc")
    ax.legend(facecolor="#1a1d27", labelcolor="#ccc")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  ROC / PR plot saved -> {save_path}")


def run_calibration_pipeline(training_results: dict) -> dict:
    """
    End-to-end calibration & threshold pipeline.
    Returns calibrated probabilities + chosen thresholds.
    """
    y_val           = training_results["y_val"]
    ens_val_probs   = training_results["ens_val_probs"]
    y_test          = training_results["y_test"]
    ens_test_probs  = training_results["ens_test_probs"]

    print("\n[Calibration]")
    calibrator = IsotonicCalibrator().fit(ens_val_probs, y_val)
    cal_val_probs  = calibrator.transform(ens_val_probs)
    cal_test_probs = calibrator.transform(ens_test_probs)

    ece_before = expected_calibration_error(y_val, ens_val_probs)
    ece_after  = expected_calibration_error(y_val, cal_val_probs)
    bs_before  = brier_score_loss(y_val, ens_val_probs)
    bs_after   = brier_score_loss(y_val, cal_val_probs)
    print(f"  ECE before: {ece_before:.4f}  after: {ece_after:.4f}")
    print(f"  Brier before: {bs_before:.4f}  after: {bs_after:.4f}")

    plot_calibration(y_val, ens_val_probs, cal_val_probs)

    print("\n[Threshold Selection — on validation set]")
    thresh_fb2    = select_threshold_f_beta(y_val, cal_val_probs, beta=2.0)
    thresh_youden = select_threshold_youden(y_val, cal_val_probs)

    print("\n-- Test Performance --")
    m_fb2    = evaluate_at_threshold(y_test, cal_test_probs, thresh_fb2,    "F2")
    m_youden = evaluate_at_threshold(y_test, cal_test_probs, thresh_youden, "Youden")

    plot_roc_pr(y_test, cal_test_probs, thresh_fb2)

    # Confusion matrices at both thresholds
    plot_confusion_matrix(
        y_test, cal_test_probs, thresh_fb2,
        label="F2-optimal",
        save_path="confusion_matrix_f2.png"
    )
    plot_confusion_matrix(
        y_test, cal_test_probs, thresh_youden,
        label="Youden",
        save_path="confusion_matrix_youden.png"
    )

    return {
        "calibrator":      calibrator,
        "cal_test_probs":  cal_test_probs,
        "thresh_fb2":      thresh_fb2,
        "thresh_youden":   thresh_youden,
        "metrics_fb2":     m_fb2,
        "metrics_youden":  m_youden,
        "ece_before":      ece_before,
        "ece_after":       ece_after,
    }
