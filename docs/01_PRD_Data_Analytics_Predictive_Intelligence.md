# Urban Disaster Response Digital Twin
## PRD Part I — Data, Analytics & Predictive Intelligence

**Version:** 2.0  
**Status:** Implementation-ready  
**Focus:** Data acquisition, SQL, statistics, classical ML, unsupervised ML and forecasting

## Scope

This document defines the data platform and predictive-intelligence layer. It covers the real-world datasets, ingestion pipeline, PostgreSQL/PostGIS schema, statistical analysis, ANOVA, PCA, clustering, regression, classification and time-series forecasting.

## Official Data Sources

### NYC 311 — Primary Dataset
**Official source:** https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9  
**Direct CSV:** https://data.cityofnewyork.us/api/views/erm2-nwe9/rows.csv?accessType=DOWNLOAD

Use 2023–2025 initially. Important fields include `unique_key`, `created_date`, `closed_date`, `agency`, `complaint_type`, `descriptor`, `location_type`, `incident_zip`, `borough`, `latitude`, `longitude` and `status`.

The source is a 311 service-request dataset, not a complete 911 emergency-dispatch dataset.

### NYC 311 Historical
**Official source:** https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2010-to-2019/76ig-c548

Use after the initial pipeline works for long-term historical modelling.

### NOAA Weather
**Official API:** https://www.ncei.noaa.gov/cdo-web/webservices/v2

Collect temperature, precipitation, snowfall, wind, humidity and visibility. Derive 1h/6h/24h rainfall and extreme-weather flags.

### NYC TLC Mobility
**Official source:** https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

Start with Yellow Taxi 2024. Use pickup/drop-off activity, trip distance and duration as a mobility/activity proxy, not as complete road-traffic ground truth.

### OpenStreetMap
**Official source:** https://www.openstreetmap.org/  
**Export:** https://www.openstreetmap.org/export

Use OSMnx, NetworkX and GeoPandas to obtain roads, intersections, road types, lengths and connectivity.

## Data Acquisition Plan

Start with only:

1. NYC 311 — 2023–2025
2. NYC TLC Yellow Taxi — 2024
3. NOAA — matching period
4. OpenStreetMap — NYC road network

Do not commit raw datasets to GitHub.

## Data Pipeline

```text
Source → Ingestion → Validation → Cleaning → Spatial Alignment
       → Temporal Alignment → Feature Engineering → PostgreSQL/PostGIS
       → ML Feature Store
```

## Central Data Grain

Use `hour × taxi_zone` as the initial modelling grain.

Create `zone_hour_features` containing incident counts, severity, resolution time, weather, mobility, road density, facility counts and historical risk.

## Database Tables

### incidents
```text
incident_id, created_at, closed_at, incident_type, descriptor,
location_type, agency, borough, zip_code, latitude, longitude, geometry
```

### weather
```text
timestamp, station_id, temperature, precipitation, wind_speed,
humidity, visibility
```

### mobility
```text
timestamp, zone_id, pickup_count, dropoff_count, trip_distance,
avg_trip_duration, mobility_density
```

### roads
```text
road_id, geometry, road_type, length, one_way
```

### zones
```text
zone_id, geometry, population, area
```

### predictions
```text
prediction_id, model_name, model_version, timestamp,
zone_id, prediction, probability
```

## Statistical Modelling

Perform EDA, correlation analysis, confidence intervals and hypothesis testing.

Example hypothesis:

**H0:** Heavy rainfall does not significantly affect incident frequency.  
**H1:** Heavy rainfall significantly affects incident frequency.

Report test statistic, p-value, confidence interval, effect size and business interpretation.

## ANOVA

Use one-way ANOVA to test whether mean resolution time differs across zones or whether incident frequency differs across weather categories. If significant, use Tukey HSD for pairwise comparisons.

## Classification

**Target:** low/medium/high risk for the next hour.

Models:

- Logistic Regression — interpretable baseline
- KNN — local-similarity baseline
- Decision Tree — rule-based nonlinear model
- Random Forest — bagging/variance reduction
- SVM — margin-based classifier
- Gradient Boosted Trees — strong nonlinear ensemble

Evaluate with Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC and confusion matrices. Prioritize high-risk recall.

## Regression

Predict the number of incidents expected in a zone during the next interval.

Models:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosted Regressor

Evaluate with MAE, RMSE and R². Linear Regression remains the baseline.

## PCA and Clustering

Standardize zone-level features, apply PCA and inspect explained variance. Then use K-Means to discover natural zone profiles. Evaluate with Silhouette Score and Davies-Bouldin Index and interpret clusters from their feature profiles.

## Time-Series Forecasting

Forecast hourly, daily and zone-level incident demand.

Models:

- Naive forecast
- Moving average
- ARIMA/SARIMA
- Random Forest
- Gradient Boosting/XGBoost
- LSTM

Use chronological train/validation/test splits. Never randomly split future observations into training data.

## Explainability

Every model should expose prediction, confidence/probability, top contributing features, model name and model version. Use coefficients, feature importance and SHAP where appropriate.

## Deliverables

- Reproducible data ingestion
- PostgreSQL/PostGIS database
- SQL analytics
- EDA
- Statistical tests and ANOVA
- PCA/K-Means
- Classification comparison
- Regression comparison
- Forecasting and LSTM experiment
- Feature store
- Explainability report
- Evaluation report

## Exit Criteria

- [ ] Data ingestion is reproducible.
- [ ] Zone-hour feature table exists.
- [ ] SQL analysis is documented.
- [ ] Statistical tests and assumptions are documented.
- [ ] Required classical ML models have meaningful baselines.
- [ ] PCA and clustering are interpreted.
- [ ] Forecasting uses chronological validation.
- [ ] Predictions can be consumed by Parts II and III.
