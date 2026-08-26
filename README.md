# 🏙️ Urban Disaster Response Digital Twin

> An end-to-end **predictive & prescriptive analytics** platform for urban disaster management, built entirely in **Python** using public NYC data (311 citizen service requests, TLC taxi mobility, NOAA weather, OSM roads).

This project demonstrates expertise across the full ML/AI spectrum: **Statistical Modelling**, **Supervised & Unsupervised Machine Learning**, **Deep Learning**, **Computer Vision**, **NLP/NLU**, **Graph Neural Networks**, **Reinforcement Learning**, **Time Series Modelling**, **Recommender Systems**, and **GenAI agent-based systems** — all integrated into a live Streamlit decision-support dashboard.

---

## 🧠 Technical Stack & Core Competencies Demonstrated

| Domain | Technologies & Algorithms Used |
|---|---|
| **Programming & Data** | **Python**, **NumPy**, **Pandas**, **GeoPandas**, PostGIS, SQLAlchemy |
| **Advanced SQL** | Window functions, spatial joins (`ST_Intersects`), CTEs, lag aggregations on 2.2M rows |
| **Statistical Modelling** | **Hypothesis testing** (Mann-Whitney U, Welch's t-test), **ANOVA** (one-way + Tukey HSD post-hoc), confidence intervals |
| **Supervised ML — Classification** | **Logistic Regression**, **Decision Trees**, **Random Forests**, **K-Nearest Neighbors**, **Support Vector Machines** (SGD-LogLoss), **Gradient Boosted Trees** (XGBoost), all via **Scikit-learn** |
| **Supervised ML — Regression** | **Linear Regression**, **Decision Tree Regressor**, **Random Forest Regressor**, **XGBoost Regressor** |
| **Unsupervised ML** | **K-Means Clustering**, **Principal Component Analysis (PCA)** for dimensionality reduction and zone risk profiling |
| **Time Series Modelling** | **ARIMA**, **LSTM (RNN)**, ML-based demand forecasting with temporal feature lags |
| **Deep Learning** | **ANN**, **CNN** (ResNet-18, ResNet-50 transfer learning), **RNN/LSTM** for sequential incident prediction |
| **Computer Vision** | **CNN**-based flood inundation classification and aerial damage severity scoring |
| **NLP / NLU** | TF-IDF + Logistic/SVM classifier, **Transformer** (DistilBERT fine-tuned) for 311 text incident classification and Named Entity Recognition |
| **Graph Neural Networks** | **GCN** (Graph Convolutional Network) and **GraphSAGE** on OSM road graph for spatial risk propagation |
| **Recommender System** | Content-based resource ranking engine using zone risk profiles and unit capability matching |
| **Reinforcement Learning** | Custom OpenAI Gym environment, **Q-Learning** (tabular), **DQN** (Deep Q-Network with PyTorch) for emergency dispatch policy optimization |
| **GenAI & Agent-Based Systems** | **Agentic LLM** decision-support summaries, structured counterfactual reasoning for scenario analysis |
| **Prescriptive Analytics** | OR-Tools VRP dispatch optimizer, multi-agent digital twin city simulator, counterfactual stress testing |
| **Probability Calibration** | `CalibratedClassifierCV` (Isotonic Regression) to convert raw scores to calibrated probabilities |

---

## 🌟 Key Platform Features

1. **Real-Time Predictive Risk & Demand Mapping** — Runs spatial predictions (LOW / MEDIUM / HIGH) and continuous incident demand forecasts across all **263 official NYC taxi zones** using calibrated XGBoost and 5 other classifiers.
2. **Dynamic Counterfactual Scenario Injection** — Sidebar controls (Rainfall Multiplier, Traffic Congestion, Hospital Capacity) physically perturb the ML feature vector before inference, producing genuine counterfactual "what-if" scenario predictions.
3. **Prescriptive Simulation & OR-Tools Optimization** — Benchmarks emergency dispatch response times, resource utilization, and unresolved incident backlogs across Flash Flood, Major Fire, Mass Casualty, and Multi-Disaster scenarios.
4. **Multimodal AI (NLP & Vision)** — Parses unstructured 311 incident texts via NLU and classifies aerial flood imagery via CNN transfer learning.
5. **Agentic GenAI Decision Support** — Automatically generates operational summaries and resource deployment recommendations for municipal dispatchers.
6. **RL Policy Benchmarking** — Compares Nearest Resource (baseline), Q-Learning, and DQN dispatch policies by mean episode reward and incident resolution rate.

---

## 📊 Classical ML Redesign & Validation

The initial ML layer collapsed to **all-LOW predictions** due to severe target imbalance (43 HIGH-risk samples out of 37,120 = 0.12%). A full **Data Layer & Target Redesign** was executed:

- **Zone Ingestion:** All **263 official TLC Taxi Zones** dissolved into PostGIS polygon geometries.
- **Timeframe Expansion:** Full **2024 calendar year** — $N = 2,277,860$ zone-hour rows ingested via NYC Open Data API.
- **Target Redesign:** Shifted to a **6-hour operational window** (0=LOW, 1-2=MEDIUM, ≥3=HIGH), expanding HIGH training instances to **30,065 rows (1.89% base rate)**.
- **Spatial Feature Store:** Zero-leakage PostGIS `ST_Intersects` polygon adjacency lags computed for `neighbor_incident_count_1h`, `3h`, `6h`, `24h`.
- **Probability Calibration:** `CalibratedClassifierCV` (Isotonic Regression) applied — Brier Score improved from 0.0150 → **0.0090**.
- **Statistical Validation:** One-way **ANOVA** and **Hypothesis Testing** (Mann-Whitney U) confirmed significant spatial variation across risk tiers (p < 0.001).

### 📈 Final Model Evaluation (Test Set)

| Model / Baseline | Accuracy | Macro F1 | HIGH Precision | HIGH Recall | ROC-AUC | PR-AUC | Brier | Lift@10% |
|---|---|---|---|---|---|---|---|---|
| Majority Class Baseline | 0.9510 | 0.3250 | 0.000 | 0.000 | 0.500 | 0.506 | 0.0122 | 0.002x |
| Persistence Baseline (6h lag) | 0.9414 | 0.5265 | 0.262 | 0.272 | 0.631 | 0.272 | 0.0150 | 3.334x |
| **XGBoost (Calibrated Isotonic)** | **0.9563** | **0.5538** | **0.556** | **0.182** | **0.980** | **0.399** | **0.0090** | **9.753x** |

> 💡 **Operational Impact:** The calibrated XGBoost model achieves a **9.75× Lift@10%**, meaning that by targeting the top 10% highest-risk zones, dispatchers capture **97.53% of all high-risk surge events** across NYC — verified via precision-recall analysis.

---

## 🖼️ Dashboard Screenshots

### 1. Streamlit Decision-Support Dashboard
Comprehensive portal with real-time choropleth risk maps, NLP text parser, aerial image classifier, prescriptive simulation, and RL policy benchmarking.
![Dashboard Overview](docs/images/dashboard_overview.png)

### 2. PostGIS Spatial Risk Grid (Storm Demo — 2024-06-03 18:00 UTC)
XGBoost predictions across 263 NYC zones during a real storm event. Colors represent LOW (green), MEDIUM (amber), HIGH (red) risk categories.
![Spatial Risk Map](docs/images/remediated_risk_map.png)

### 3. Zone Inspector & Feature Attribution
Per-zone deep-dive: predicted class probabilities, 1-hour demand forecast, and top contributing features from the model explanation layer.
![Zone Inspector](docs/images/risk_map_hover.png)

---

## 🛠️ Setup & Local Running

```bash
# 1. Clone
git clone https://github.com/aryan-chopra-dev/Urban-Disaster-Response-Digital-Twin.git
cd Urban-Disaster-Response-Digital-Twin

# 2. Start backend services (PostgreSQL + PostGIS)
docker-compose up -d

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Run data ingestion & ML training
python scratch/run_full_ingestion.py
python scratch/run_full_classical_ml_experiment.py

# 5. Launch dashboard
streamlit run dashboard/app.py
```


---

## 🌟 Key Features

1. **Predictive Risk & Demand Mapping:** Runs real-time spatial predictions (LOW, MEDIUM, HIGH risk) and continuous incident demand forecasts across all 263 official NYC taxi zones.
2. **Prescriptive Simulation & Optimization:** Benchmarks emergency dispatch response times, resource utilization, and unresolved incident backlogs under various storm and fire scenarios.
3. **Multimodal AI (NLP & Vision):** Parses unstructured 311 incident texts and processes aerial flood imagery to extract disaster types, severity, and location entities.
4. **Agentic Decision Support:** Automatically generates operational summaries, resource warnings, and strategy recommendations for municipal response dispatchers.

---

## 📊 Project Architecture

### 📁 Codebase Structure
- `src/data/`: Spatial taxi zone ingestion, NOAA weather archive extraction, monthly 311 API crawler, feature store creation, and PostGIS neighbor adjacency graph calculation.
- `src/statistics/`: Spatiotemporal correlation analysis, hypothesis testing, and ANOVA across zones.
- `src/models/`: Classical machine learning models (XGBoost, Random Forest, Logistic Regression, KNN, Decision Tree, SGD SVM), custom preprocessors, probability calibration, and RL training scripts.
- `src/nlp/`: 311 service request text classification and NLU parsing.
- `src/vision/`: Image classification for flood inundation and damage severity.
- `src/optimization/`: Emergency unit routing solver powered by Google OR-Tools.
- `src/simulation/`: Multi-agent digital twin simulator for event dispatch stress testing.
- `dashboard/`: Streamlit interactive web portal for decision support.

---

## 🏁 Classical ML Redesign & Validation

Initially, the classical machine learning layer faced extreme target imbalance (only 43 high-risk incidents out of 37,120 records) due to data scarcity (11-day window) and an excessively rare 1-hour target horizon, collapsing 5/6 models to predict only LOW risk.

We successfully executed a comprehensive **Data Layer & Classical ML Target Redesign**:
- **Zone Ingestion:** Dissolved and loaded all **263 official TLC Taxi Zones** into PostGIS.
- **Timeframe Expansion:** Expanded data ingestion to the **full calendar leap year 2024** ($N = 2,277,860$ zone-hour rows).
- **Target Redesign:** Transitioned to a **6-hour operational shift window (0=LOW, 1-2=MEDIUM, $\ge 3$=HIGH)**, expanding high-risk training instances to 30,065 rows ($1.89\%$ base rate).
- **Spatial Feature Store:** Computed zero-leakage PostGIS spatial polygon adjacency lags (`neighbor_incident_count_1h`, `3h`, `6h`, `24h`) and historical lags.
- **Probability Calibration:** Fitted `CalibratedClassifierCV` (Isotonic) to achieve near-perfect probability scores (Brier Score = **0.0090**).

### 📈 Evaluation Metrics Summary

| Model / Baseline | Accuracy | Macro F1 | HIGH Precision | HIGH Recall | HIGH F1 | ROC-AUC | PR-AUC | Brier Score | R@10% | Lift@10% |
|---|---|---|---|---|---|---|---|---|---|---|
| **Majority Class Baseline** | 0.9510 | 0.3250 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.5061 | 0.0122 | 0.0002 | 0.002x |
| **Persistence Baseline (6h lag)** | 0.9414 | 0.5265 | 0.2623 | 0.2717 | 0.2670 | 0.6311 | 0.2715 | 0.0150 | 0.3334 | 3.334x |
| **7-Day Moving Avg Baseline** | 0.9281 | 0.3209 | 0.0000 | 0.0000 | 0.0000 | 0.4884 | 0.0061 | 0.0122 | 0.0706 | 0.706x |
| **XGBoost (Calibrated Isotonic)** | **0.9563** | **0.5538** | **0.5560** | **0.1822** | **0.2745** | **0.9797** | **0.3990** | **0.0090** | **0.9753** | **9.753x** |

> 💡 **Operational Impact:** By targeting the top 10% highest predicted risk zones, municipal dispatchers capture **97.53% of all high-risk incident surges** across New York City (a **9.75x lift** over random guessing).

---

## 🖼️ Proofs & Screenshots

### 1. Decision-Support Dashboard Overview
A comprehensive dashboard featuring real-time risk maps, multimodal NLP text parsing, aerial vision classification, prescriptive optimization, and RL policy benchmarking.
![Dashboard Overview](docs/images/dashboard_overview.png)

### 2. Spatial PostGIS Risk Grid (Storm Demo)
Predictive map highlighting dynamic risk regions during a simulated severe storm event in NYC.
![Remediated Risk Map](docs/images/remediated_risk_map.png)

### 3. Detailed Zone Inspector
Deep-dive explanation showing feature attributions and class probabilities for selected taxi zones.
![Zone Inspector Hover](docs/images/risk_map_hover.png)

---

## 🛠️ Project Setup & Local Running

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/aryan-chopra-dev/Urban-Disaster-Response-Digital-Twin.git
   cd Urban-Disaster-Response-Digital-Twin
   ```

2. **Backend Services Setup (PostgreSQL + PostGIS + pgAdmin):**
   Ensure Docker is running and spin up services:
   ```bash
   docker-compose up -d
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run End-to-End Data Ingestion & ML Training:**
   ```bash
   python scratch/run_full_ingestion.py
   python scratch/run_full_classical_ml_experiment.py
   ```

5. **Start Streamlit Dashboard:**
   ```bash
   streamlit run dashboard/app.py
   ```
