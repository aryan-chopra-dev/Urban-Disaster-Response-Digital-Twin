# Classical ML Final Comparison & Diagnostic Report

This report presents the final diagnostic pass on the classical machine learning layer of the Urban Disaster Response Digital Twin. It audits the dataset boundaries, target definitions, features, class weights, decision thresholds, and binary performance metrics.

---

## 1. NYC Zone Ingestion Audit

The previous ingestion process truncated the official NYC Taxi Zones to 256 records. Our audit reveals the following details from the official TLC source:

*   **Total Zones in Official TLC GeoJSON:** 263
*   **Total Zones after Deduplication:** 263
*   **Total Zones after dissolving multipart geometries (e.g., Staten Island/parks):** 263
*   **Total Zones loaded into PostGIS:** 263 (in the raw shapefile), but sliced to 256 in the database pipeline due to a legacy hardcoded limit matching the old synthetic rectangular grid.
*   **Recommendation:** Truncating to 256 zones drops 7 real geographical zones. The project should be modified in the future to ingest all 263 zones to ensure complete municipal coverage.

---

## 2. Target Definition Audit

The classification target `future_high_risk` is defined as follows:

*   **Formula:** `future_high_risk = classify(future_incident_count_1h)`
*   **Horizon:** 1 hour forward (`shift(-1)`).
*   **Source Variable:** `incident_count` (spatial-temporal count of active 311 service requests).
*   **Threshold Type:** Fixed.
    *   **LOW (0):** 0 incidents
    *   **MEDIUM (1):** 1 or 2 incidents
    *   **HIGH (2):** 3 or more incidents
*   **Splits Chronology:**
    *   **Train:** ends `2025-12-26 00:00` (37,120 rows)
    *   **Validation:** ends `2025-12-28 00:00` (12,288 rows)
    *   **Test:** ends `2025-12-31 00:00` (18,432 rows)

### Class Distribution Metrics

| Split | LOW Class Count (%) | MEDIUM Class Count (%) | HIGH Class Count (%) |
|---|---|---|---|
| **Train** | 36,137 (97.35%) | 940 (2.53%) | **43 (0.12%)** |
| **Validation** | 11,233 (91.41%) | 1,023 (8.33%) | **32 (0.26%)** |
| **Test** | 16,653 (90.35%) | 1,701 (9.23%) | **78 (0.42%)** |

### Class Distribution by Temporal Slices
*   **By Year:** All data is in 2025 (12-day demo span).
*   **By Month:** All data is in December (Month 12).
*   **Core Diagnostic:** The **HIGH class has only 43 examples in the entire training set**. This is mathematically insufficient for complex classifiers (RF, SVM, XGBoost) to learn generalizable decision boundaries.

---

## 3. Feature Signal Audit

We computed feature variance and Mutual Information (MI) with the target on the training set:

| Feature | Variance | Mutual Information | Predictive Signal Assessment |
|---|---|---|---|
| `temperature` | 7.4519 | 0.0399 | Moderate global weather correlation |
| `zone_risk_percentile` | 0.0058 | 0.0374 | High local historical risk correlation |
| `wind_speed` | 3.3846 | 0.0321 | Weather correlation |
| `day_of_week` | 4.4508 | 0.0309 | Strong temporal periodicity |
| `precipitation_24h` | 2.1493 | 0.0204 | Accumulation signal |
| `road_density` | 24.2933 | 0.0180 | Static spatial density |
| `zone_id` | 5874.17 | 0.0178 | Spatial index proxy |
| `severity_score` | 0.1132 | 0.0118 | Local situation index |
| `precipitation_1h` | 0.1367 | **0.0000** | **No signal** (immediate rain has 0 correlation) |
| `extreme_weather_flag`| 0.0000 | **0.0000** | **No signal** (zero variance) |
| `hist_incident_count_7d`| 0.0000| **0.0022** | **No signal** (truncated training range yields 0.0) |
| `hist_incident_count_30d`| 0.0000| **0.0007** | **No signal** (truncated training range yields 0.0) |

*Core Diagnostic:* Lags (7d, 30d) and extreme weather indicators are zero-variance fill fallbacks because the **11-day dataset is too short to look back 7 or 30 days**. The model is predicting without any historical temporal memory.

---

## 4. Class-Weight Audit

We verified the class-weight implementation on each classifier step:

-   **Logistic Regression:** `class_weight="balanced"` (Yes)
-   **Decision Tree:** `class_weight="balanced"` (Yes)
-   **Random Forest:** `class_weight="balanced"` (Yes)
-   **SVM:** `class_weight="balanced"` (Yes)
-   **XGBoost:** fit via dynamic `sample_weight` calculation:
    -   Effective Class Weights:
        -   **LOW (Class 0):** `0.342`
        -   **MEDIUM (Class 1):** `13.16`
        -   **HIGH (Class 2):** `287.75`
    -   *Assessment:* XGBoost fit weights are mathematically correct, but the massive scale ratio ($1:840$) makes gradient updates unstable.

---

## 5. Threshold Implementation Audit

*   **Mathematical Decision Rule:**
    $$\text{Prediction} = \begin{cases} \text{HIGH} & \text{if } P(\text{HIGH}) \ge t_{\text{high}} \\ \text{MEDIUM} & \text{if } P(\text{MEDIUM}) \ge t_{\text{med}} \\ \text{LOW} & \text{otherwise} \end{cases}$$
*   **Threshold Selection:** Selected strictly on **Validation Set** to prevent data leakage. Test set was not used.

### Top 10 Highest-Risk Validation Samples Probabilities

#### Logistic Regression ($t_{\text{high}}=0.32$, $t_{\text{med}}=0.80$)
| Index | P(LOW) | P(MEDIUM) | P(HIGH) | Predicted Class | Actual Class |
|---|---|---|---|---|---|
| 5253 | 0.0000 | 0.3858 | 0.6142 | 2 (HIGH) | 1 |
| 2309 | 0.0000 | 0.3953 | 0.6047 | 2 (HIGH) | 0 |
| 5286 | 0.0000 | 0.4114 | 0.5886 | 2 (HIGH) | 0 |
| 5754 | 0.0000 | 0.4429 | 0.5571 | 2 (HIGH) | 0 |
| 5359 | 0.0000 | 0.4638 | 0.5362 | 2 (HIGH) | 0 |

#### Random Forest ($t_{\text{high}}=0.52$, $t_{\text{med}}=0.60$)
| Index | P(LOW) | P(MEDIUM) | P(HIGH) | Predicted Class | Actual Class |
|---|---|---|---|---|---|
| 4855 | 0.1856 | 0.1884 | 0.6260 | 2 (HIGH) | 1 |
| 5524 | 0.2060 | 0.1812 | 0.6128 | 2 (HIGH) | 0 |
| 4763 | 0.2240 | 0.1657 | 0.6103 | 2 (HIGH) | 0 |
| 5479 | 0.1421 | 0.2699 | 0.5879 | 2 (HIGH) | 1 |
| 3559 | 0.1506 | 0.2983 | 0.5510 | 2 (HIGH) | 2 |

---

## 6. Binary HIGH vs NOT_HIGH Comparison

To evaluate predictive performance isolated to the minority class (HIGH = 0.42% of test set), we framed a secondary binary experiment:

| Model | ROC-AUC | PR-AUC | Test Precision | Test Recall | Test F1 | P@10 | R@10 | Lift@10 |
|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.6523 | 0.0126 | 1.85% | 20.51% | 0.0339 | 0.00% | 0.00% | 0.00 |
| **Random Forest** | 0.5741 | 0.0068 | 1.22% | 2.56% | 0.0165 | 0.00% | 0.00% | 0.00 |
| **XGBoost** | 0.6416 | 0.0099 | 0.00% | 0.00% | 0.0000 | 0.00% | 0.00% | 0.00 |
| **SVM** | 0.7312 | 0.0100 | 0.71% | 1.28% | 0.0091 | 0.00% | 0.00% | 0.00 |

*Assessment:* The PR-AUC is extremely low ($\approx 0.01$) across all models. Top-10 predictions do not yield any true positives (Precision@10 = 0.00) on the chronological test split.

---

## 7. Operational Threshold Evaluation

We evaluated validation-derived operating points for Logistic Regression on the validation set:

1.  **Maximize F1:** Threshold = `0.58`. Test Precision: `2.49%`, Test Recall: `17.95%`, F1: `0.0437`.
2.  **Maximize Recall (Precision $\ge 0.05$):** No threshold exists on validation/test that achieves Precision $\ge 0.05$ due to severe noise.
3.  **Maximize F-beta ($\beta=2$, recall-heavy):** Threshold = `0.2268`. Test Precision: `1.85%`, Test Recall: `20.51%`, F1: `0.0339`.
4.  **Operational Recommendation:** For disaster staging, **$\beta=2$ threshold optimization** is appropriate because missing a high-risk zone (False Negative) has a far higher cost than stage positioning a unit under a false alarm (False Positive).

---

## 8. Spatial Demo Check (2025-12-30 10:00)

| Model | LOW | MEDIUM | HIGH | Max P(HIGH) |
|---|---|---|---|---|
| **Logistic Regression** | 246 | 0 | 10 | 77.67% |
| **KNN** | 236 | 20 | 0 | 20.00% |
| **Random Forest** | 256 | 0 | 0 | 20.05% |
| **XGBoost** | 256 | 0 | 0 | 0.74% |

---

## 9. Demand Model Verification

*   **Raw Prediction Statistics (Test Set):**
    *   **Minimum:** `0.0000` incidents/hour
    *   **Maximum:** `2.1721` incidents/hour
    *   **Mean:** `0.1457` incidents/hour
    *   **Unique Predictions:** 10,856 unique values.
*   **Assessment:** The regression model successfully generates **zone-specific demand forecasts**. In the UI, values are printed to 4 decimal places, preventing rounding collapse.

---

## 10. Core Dataset Design Problems

1.  **Chronological Range Limitation:** The 11-day span prevents lag features (7d, 30d) from populating, removing temporal history.
2.  **Horizon Volatility:** Predicting a single hour forward introduces high spatial sparsity (most hours have 0 incidents everywhere).
3.  **Suggested Upgrades:**
    *   **Target Aggregation:** Redefine the target as a 3-hour or 6-hour rolling incident summation.
    *   **Spatial Lags:** Add spatial lag features (aggregate incident counts of adjacent zones via a spatial adjacency matrix).

---

## 11. Final Classical ML Layer Classification

Based on empirical evidence and diagnostic checks, the Classical ML layer is classified as:

### **D. DATASET/TARGET REDESIGN REQUIRED**

*   **Reasoning:** Although the code executes, the target has a severe class scarcity (43 positive training instances out of 37,120 records), and the 11-day chronological span removes vital temporal lag features. Training a reliable classifier is not possible under these conditions.
