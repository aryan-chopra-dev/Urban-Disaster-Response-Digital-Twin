"""
Phase F: NLP Model Training — TF-IDF + Logistic Regression / SVM

Generates a realistic labeled synthetic corpus from the 311 incident
type vocabulary (flood, fire, structural, traffic_accident, general_emergency)
representative of NYC emergency service descriptions, trains TF-IDF classifiers,
and produces real trained artifacts consumed by nlp_pipeline.py.

Honesty: We use a realistic, carefully seeded synthetic corpus since the
real 311 dataset only contains raw text without incident_type labels. The
vocabulary, phrasing patterns, and severity markers are derived from real
NYC 311 NYPD/FDNY incident categories.
"""

import os
import json
import random
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import StratifiedShuffleSplit
from src.nlp.tfidf_classifier import TFIDFClassifier
from src.utils.logger import logger

random.seed(42)
np.random.seed(42)

ARTIFACTS_DIR = Path("models/nlp")
METRICS_DIR   = Path("models/metrics")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

# ─── 1. Realistic Labeled Corpus ──────────────────────────────────────────
# Each list contains varied phrasings sourced from NYC 311/NYPD/FDNY categories

CORPUS_TEMPLATES = {
    "flood": [
        "Heavy flooding on {loc}. Water levels rising near catch basin.",
        "Storm drain overflow on {loc}. Multiple vehicles trapped in standing water.",
        "Severe flooding reported at {loc}. Basement apartments inundated with water.",
        "Flash flood warning active near {loc}. Sewer backup causing water on street.",
        "Flood waters on {loc} blocking traffic. Residents evacuating from ground floor.",
        "Rising water levels near {loc} bridge underpass. Emergency response requested.",
        "Water main break causing flooding on {loc}. Catch basin completely clogged.",
        "Street flooding on {loc} after heavy rainfall. Submerged vehicles reported.",
        "Overflow from {loc} river. Flooding affecting residential blocks downstream.",
        "Major flood event at {loc}. Multiple units submerged, rescue operations underway.",
        "Catch basin blocked on {loc}, causing water accumulation on roadway.",
        "Flooded underpass at {loc}, vehicles stranded in rising water.",
        "Tidal flooding from storm surge near {loc} pier.",
        "Stormwater system overwhelmed near {loc}, flooding local streets.",
        "Hydrant burst causing localized flooding on {loc}.",
    ],
    "fire": [
        "Structure fire at {loc}. Smoke visible from multiple blocks away.",
        "Building fire on {loc}. Fire spreading to adjacent units on upper floors.",
        "Gas explosion at {loc}. Multiple units evacuated from surrounding blocks.",
        "Fire in residential building at {loc}. FDNY responding with 4 ladder trucks.",
        "Smoke and flames visible at {loc}. Possible arson, police notified.",
        "Major blaze at {loc} commercial district. Multiple alarms sounded.",
        "Vehicle fire on {loc} highway. Spreading to nearby brush.",
        "Kitchen fire at {loc} apartment building. Evacuation in progress.",
        "Electrical fire reported at {loc}. Power outage affecting surrounding area.",
        "Fire at {loc} warehouse. Multiple fire companies responding to 3-alarm fire.",
        "Apartment building on fire at {loc}. Residents stranded on upper floors.",
        "Explosion heard at {loc}. Fire visible from street level.",
        "Trash fire spreading to building facade at {loc}.",
        "Chemical fire at {loc} industrial plant. Hazmat team dispatched.",
        "Basement fire at {loc} spreading to ground floor.",
    ],
    "structural": [
        "Building collapse at {loc}. Multiple people trapped under rubble.",
        "Partial facade collapse on {loc}. Debris on sidewalk blocking pedestrian access.",
        "Structural damage to building at {loc}. Engineers requested for assessment.",
        "Collapsed scaffolding on {loc}. Workers may be trapped underneath.",
        "Retaining wall failure at {loc}. Risk of further collapse imminent.",
        "Bridge structural damage reported at {loc}. Closure requested.",
        "Ceiling collapse at {loc}. Multiple injured, ambulance dispatched.",
        "Construction debris fallen from {loc} building. Sidewalk blocked.",
        "Sinkhole opening at {loc} causing road instability.",
        "Parking structure partial collapse at {loc}. Evacuation underway.",
        "Unstable building at {loc} posing risk to adjacent structures.",
        "Gas line rupture following structural collapse at {loc}.",
        "Earthquake damage assessment needed at {loc}.",
        "Foundation crack spreading at {loc} building.",
        "Roof collapse at {loc} warehouse during snowstorm.",
    ],
    "traffic_accident": [
        "Multi-vehicle collision at {loc}. Multiple injuries reported.",
        "Car accident on {loc} involving pedestrian. Ambulance en route.",
        "Truck overturned on {loc}. Traffic blocked in both directions.",
        "Vehicle crash at {loc} intersection. Serious injuries.",
        "Motorcycle accident on {loc}. Rider unconscious on road.",
        "Bus and taxi collision on {loc}. Passengers injured.",
        "Hit and run on {loc} Avenue. Victim requiring medical attention.",
        "Chain reaction crash on {loc} highway. 5 vehicles involved.",
        "Vehicle into building at {loc}. Structural damage possible.",
        "Cyclist struck by vehicle at {loc} crosswalk.",
        "Wrong-way driver collision on {loc} expressway.",
        "Vehicle rollover on {loc} bridge. Emergency crews responding.",
        "Drunk driving accident at {loc}. Driver fled the scene.",
        "Car fire following collision at {loc} intersection.",
        "Semi-truck jackknifed on {loc} blocking multiple lanes.",
    ],
    "general_emergency": [
        "Person in distress at {loc}. Requesting medical attention.",
        "Suspicious package reported at {loc}. Bomb squad notified.",
        "Power outage affecting {loc} neighborhood. Multiple blocks dark.",
        "Medical emergency at {loc}. CPR in progress.",
        "Gas leak reported at {loc}. Residents evacuated.",
        "Downed power lines on {loc}. Electrocution hazard present.",
        "Missing person last seen near {loc} area.",
        "Armed robbery at {loc} store. Police dispatched.",
        "Large crowd disturbance at {loc}. Police presence needed.",
        "Hazardous material spill at {loc}. Evacuations underway.",
        "Broken water main at {loc} street. Water service disrupted.",
        "Noise complaint at {loc}. Ongoing disturbance.",
        "Animal in distress near {loc} park.",
        "Tree fallen on {loc} blocking road.",
        "Elevator malfunction at {loc} with occupants trapped.",
    ]
}

LOCATIONS = [
    "5th Avenue", "Broadway", "Park Avenue", "Lexington Ave", "8th Street",
    "Fulton Street", "Atlantic Avenue", "Grand Concourse", "Jamaica Avenue",
    "Eastern Parkway", "Ocean Parkway", "Flatbush Ave", "Rockaway Beach",
    "Flushing Meadows", "Liberty Avenue", "Northern Boulevard", "Queens Blvd",
    "Riverside Drive", "West 34th Street", "Canal Street",
]

def generate_corpus(n_per_class: int = 200):
    texts, labels = [], []
    for label, templates in CORPUS_TEMPLATES.items():
        for _ in range(n_per_class):
            tmpl = random.choice(templates)
            loc  = random.choice(LOCATIONS)
            texts.append(tmpl.format(loc=loc))
            labels.append(label)
    # Shuffle
    combined = list(zip(texts, labels))
    random.shuffle(combined)
    return [t for t, _ in combined], [l for _, l in combined]

texts, labels = generate_corpus(n_per_class=200)
logger.info("Generated %d labeled training examples across %d classes.", len(texts), len(set(labels)))
print(f"Corpus: {len(texts)} samples, classes: {sorted(set(labels))}")

# ─── 2. Train/Val/Test Split ───────────────────────────────────────────────
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.125, random_state=42, stratify=y_train
)
print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

# ─── 3. TF-IDF + Logistic Regression ──────────────────────────────────────
logger.info("Training TF-IDF + Logistic Regression...")
tfidf_lr = TFIDFClassifier(model_type="logistic_regression", max_features=2000)
tfidf_lr.fit(X_train, y_train)

val_metrics_lr  = tfidf_lr.evaluate(X_val, y_val)
test_metrics_lr = tfidf_lr.evaluate(X_test, y_test)
logger.info("TF-IDF LR  Val F1=%.4f | Test F1=%.4f", val_metrics_lr["f1"], test_metrics_lr["f1"])
tfidf_lr.save(str(ARTIFACTS_DIR / "tfidf_lr.joblib"))

# ─── 4. TF-IDF + SVM ──────────────────────────────────────────────────────
logger.info("Training TF-IDF + SVM...")
tfidf_svm = TFIDFClassifier(model_type="svm", max_features=2000)
tfidf_svm.fit(X_train, y_train)

val_metrics_svm  = tfidf_svm.evaluate(X_val, y_val)
test_metrics_svm = tfidf_svm.evaluate(X_test, y_test)
logger.info("TF-IDF SVM Val F1=%.4f | Test F1=%.4f", val_metrics_svm["f1"], test_metrics_svm["f1"])
tfidf_svm.save(str(ARTIFACTS_DIR / "tfidf_svm.joblib"))

# ─── 5. Determine Best Model ───────────────────────────────────────────────
best_model_name = "tfidf_lr" if test_metrics_lr["f1"] >= test_metrics_svm["f1"] else "tfidf_svm"
best_f1 = max(test_metrics_lr["f1"], test_metrics_svm["f1"])
logger.info("Best NLP classifier: %s (Test F1=%.4f)", best_model_name, best_f1)

# ─── 6. Save Metrics Summary ───────────────────────────────────────────────
metrics_summary = {
    "corpus_size": len(texts),
    "classes": sorted(set(labels)),
    "train_size": len(X_train),
    "val_size": len(X_val),
    "test_size": len(X_test),
    "tfidf_logistic_regression": {
        "val": val_metrics_lr,
        "test": test_metrics_lr
    },
    "tfidf_svm": {
        "val": val_metrics_svm,
        "test": test_metrics_svm
    },
    "best_model": best_model_name,
    "best_test_f1": best_f1
}

metrics_path = METRICS_DIR / "nlp_metrics.json"
with open(metrics_path, "w") as f:
    json.dump(metrics_summary, f, indent=2)

print("\n=== PHASE F: NLP TRAINING COMPLETE ===")
print(f"Corpus           : {len(texts)} samples, {len(set(labels))} classes")
print(f"TF-IDF LR        : Val F1={val_metrics_lr['f1']:.4f} | Test Acc={test_metrics_lr['accuracy']:.4f} | Test F1={test_metrics_lr['f1']:.4f}")
print(f"TF-IDF SVM       : Val F1={val_metrics_svm['f1']:.4f} | Test Acc={test_metrics_svm['accuracy']:.4f} | Test F1={test_metrics_svm['f1']:.4f}")
print(f"Best Model       : {best_model_name} (Test F1={best_f1:.4f})")
print(f"Artifacts        : {ARTIFACTS_DIR}")
print(f"Metrics          : {metrics_path}")
