# Methodology Report: Sepsis Onset Prediction Under Label Noise

## 1. Introduction
The objective of this project is to predict sepsis onset 6 hours before a physician's recorded diagnosis using ICU patient data. The challenge involves addressing irregular time-series with high missingness (up to 60%), noisy labels (due to delayed or inconsistent physician recordings), and ensuring strict prevention of temporal data leakage. 

## 2. Handling Irregular and High-Missingness Time-Series
The dataset consists of continuous and categorical variables measured irregularly (e.g., vitals measured hourly, labs every 12 hours).

**Methodology:**
- **Imputation via Carry-Forward (LOCF):** Last-Observation-Carried-Forward (LOCF) was applied to vitals and labs strictly within the past history of each patient to prevent future leakage. 
- **Causal Rolling Windows:** Feature engineering involves calculating running statistics (mean, standard deviation, min, max) within strict backward-looking time windows (2, 6, and 12 hours). No future data was used to compute these statistics.
- **Clinical Scores Proxy:** Simplified medical proxy scores (SOFA proxy and qSOFA) were computed at each timestamp to give the model higher-level clinical context.
- **Median Imputation Strategy:** Missing features at the onset of ICU admission (cold starts) were imputed using median values computed **exclusively** on the training set.

## 3. Strict Prevention of Temporal Data Leakage
Temporal leakage is a significant risk in time-series health data modeling. Our pipeline applies rigorous guardrails:
- **Feature Computation:** All rolling statistics use only past observations ($t - W \le \text{time} \le t$).
- **Target Formulation:** The target label is set to 1 only if the true physician diagnosis occurs within the *forward-looking* window $(t, t + 6 \text{ hours}]$.
- **Cross-Validation Splitting:** Instead of random row-wise splitting, the dataset is split using a `temporal_patient_split` (by first admission time). This ensures that patients from the past are strictly used to predict patients admitted in the future, effectively mimicking a real-world deployment scenario.

## 4. Label Noise Detection & Mitigation Strategy
Physician labels are inherently noisy—often recorded late or sometimes missed entirely.

**Methodology:**
- **Confident Learning for Noise Detection:** We trained a fast Logistic Regression model via Stratified K-Fold to generate Out-Of-Fold (OOF) probabilities for every sample. 
- **Flagging Suspicious Labels:** Using the OOF probabilities, we flagged samples where the physician label strongly disagreed with the model's high-confidence prediction (e.g., Physician=0 but Model Confidence > 0.85). 
- **Sample Down-weighting:** Suspicious, noisy samples were not removed but down-weighted during training (weight=0.20), preventing the model from overfitting to bad labels while maintaining data volume.
- **Boundary Label Smoothing:** For highly uncertain samples (OOF probability near 0.5), we applied soft label smoothing (blending the target toward 0.5) to prevent the model from assigning overconfident gradients to ambiguous boundary cases.

## 5. Model Architecture & Training
- **Algorithm:** An ensemble of LightGBM and XGBoost was trained using the noise-adjusted sample weights and soft labels. Tree-based models naturally handle non-linear clinical interactions effectively.
- **Class Imbalance:** Dynamic scaling of the positive class weight was incorporated into the training objectives to handle the rarity of sepsis events compared to negative background rows.

## 6. Model Calibration and Threshold Selection
Accurate probability estimation is vital in clinical alert systems to avoid alert fatigue.

**Methodology:**
- **Calibration:** An Isotonic Regression calibrator was fit on the validation predictions to map raw ensemble scores to true empirical probabilities. 
- **Evaluation:** The Expected Calibration Error (ECE) and Brier Score were evaluated before and after calibration, showing the calibration successfully realigned probabilities closer to their empirical frequencies.
- **Threshold Selection:** 
  - **F2-Score Optimal:** The primary threshold was chosen by maximizing the $F_{\beta=2}$ score on the validation set. $F_2$ heavily penalizes False Negatives (prioritizing recall), which is crucial for a life-saving sepsis alert.
  - **Youden's J Statistic:** A secondary threshold maximizing Sensitivity + Specificity - 1 was calculated to assess a balanced operating point.

## 7. Results and Deliverables
The evaluation results, including metrics (AUROC, AUPRC, F1, Sensitivity, Specificity), Reliability Diagrams (Calibration Curves), Precision-Recall Curves, and Styled Confusion Matrices were generated and saved by the pipeline for review.

**Conclusion:** The implemented pipeline robustly addresses high-missingness, prevents temporal data leakage, mitigates label noise, and produces a well-calibrated, threshold-optimized alert system ready for clinical application.
