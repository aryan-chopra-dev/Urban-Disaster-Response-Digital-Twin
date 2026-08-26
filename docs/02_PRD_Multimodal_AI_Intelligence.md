# Urban Disaster Response Digital Twin
## PRD Part II — Multimodal AI Intelligence

**Version:** 2.0  
**Status:** Implementation-ready  
**Focus:** NLP/NLU, computer vision, graph learning and recommendations

## Scope

Part II consumes Part I's features and predictions and adds unstructured-text, image and graph intelligence.

## Data Inputs

### NYC 311
https://data.cityofnewyork.us/Social-Services/311-Service-Requests-from-2020-to-Present/erm2-nwe9

Use complaint type, descriptor, location type, agency, address/street and borough fields that are actually populated.

### Computer Vision Sources
- SpaceNet: https://spacenet.ai/
- xView: https://xviewdataset.org/

Select one focused disaster-imagery task for the first version, such as flood/damage detection. Do not attempt to process a global satellite archive.

### Road Graph
OpenStreetMap: https://www.openstreetmap.org/  
Export: https://www.openstreetmap.org/export

Use OSMnx, NetworkX, GeoPandas and PyTorch Geometric.

# 1. NLP/NLU

## Objective

Convert incident text into structured information.

Example:

> Several vehicles trapped due to flooding near the bridge.

Expected structured output:

```text
incident_type = flood
severity = high
location_entity = bridge
resource_requirement = rescue
vehicle_involvement = true
```

## Tasks

1. Incident classification
2. Severity classification
3. Entity extraction
4. Location extraction
5. Resource-requirement extraction

Severity labels must be derived from documented rules or human annotation; do not claim that 311 contains a ground-truth emergency-severity field unless the selected data actually provides one.

## NLP Model Progression

```text
TF-IDF → Logistic Regression
TF-IDF → SVM
Transformer → Classification / NER
```

Use Hugging Face Transformers for the advanced model.

## NLP Evaluation

Classification:

- Precision
- Recall
- F1
- Confusion Matrix

NER:

- Entity Precision
- Entity Recall
- Entity F1

# 2. Computer Vision

## Objective

Detect flood or disaster damage from public aerial/satellite imagery.

## Pipeline

```text
Image → preprocessing → CNN baseline → transfer learning → ResNet/EfficientNet → U-Net where appropriate
```

## Outputs

```text
damage_probability
flood_probability
affected_area
road_damage_probability
confidence
```

Where source metadata permits, attach image predictions to latitude, longitude and timestamp so they can feed the spatial risk layer.

## Evaluation

Classification:

- Accuracy
- Precision
- Recall
- F1
- ROC-AUC

Segmentation:

- IoU
- Dice Score
- Precision
- Recall

# 3. Graph Construction

Represent the city road network as a graph.

### Nodes

- Road intersections
- Important facilities
- Incident locations
- Emergency facilities

### Edges

- Road connections
- Travel paths

### Node Features

```text
incident_count
risk_score
mobility
population
weather
resource_availability
```

### Edge Features

```text
distance
estimated_travel_time
road_type
road_length
congestion
blocked
```

# 4. Graph Neural Network

Primary task:

> Predict the probability that a road/intersection becomes high-risk during the next time interval.

## Required Baselines

Before GNN, train:

- Logistic Regression
- Random Forest
- XGBoost

Then train:

- GCN
- GraphSAGE

Optional:

- GAT

The key experiment is whether graph-aware learning improves over tabular models.

## Evaluation

- F1
- ROC-AUC
- PR-AUC
- Precision
- Recall

# 5. Emergency Resource Recommendation

Given an incident, rank candidate resources.

Inputs:

```text
incident_type
severity
location
risk_score
traffic
weather
road_status
resource_type
resource_location
resource_availability
estimated_travel_time
```

Output:

```text
resource_id
recommended_route
estimated_time
confidence
alternative_options
```

## Ranking Score

```text
Score =
w1 × proximity
+ w2 × suitability
+ w3 × estimated_response_time
+ w4 × availability
+ w5 × road_safety
+ w6 × historical_success
```

Where possible, learn/tune weights from validation data instead of hard-coding them.

## Recommendation Evaluation

Use:

- Precision@K
- Recall@K
- MRR
- NDCG

Baselines:

- Nearest resource
- Shortest ETA
- Random available resource

# 6. Multimodal Fusion

Combine:

```text
311 incident information
+
NLP features
+
CV outputs
+
weather
+
mobility
+
road graph
+
GNN risk
```

Example output:

```text
NLP → bridge inaccessible
CV → flood probability high
Weather → heavy rainfall
Mobility → high activity
GNN → road risk high
ML → zone risk high
```

Combined result:

> Critical operational risk.

# 7. API

Use FastAPI endpoints:

```text
POST /analyze/text
POST /analyze/image
POST /graph/risk
POST /recommend/resources
```

Responses should include prediction, confidence, model, model version and explanation.

# 8. Human-in-the-Loop

The system must not autonomously control real emergency infrastructure. Every recommendation must display confidence, reasons and alternatives.

# 9. Deliverables

- NLP preprocessing
- TF-IDF + Logistic Regression
- TF-IDF + SVM
- Transformer classifier/NER
- CV data pipeline
- CNN baseline
- Transfer-learning model
- U-Net where appropriate
- OSM graph pipeline
- GCN
- GraphSAGE
- Resource-ranking model
- Recommendation evaluation
- Multimodal fusion
- FastAPI endpoints
- Dashboard integration

## Exit Criteria

- [ ] Text can be converted into structured incident information.
- [ ] CV produces geographically usable outputs.
- [ ] Road graph is reproducibly generated.
- [ ] GNN is compared against non-graph baselines.
- [ ] Recommendations outperform at least one simple baseline.
- [ ] Outputs are consumable by Part III.
