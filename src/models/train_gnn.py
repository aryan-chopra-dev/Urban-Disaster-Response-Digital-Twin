"""
Phase H: Graph Neural Network Training — GCN & GraphSAGE

Builds a zone adjacency graph from PostGIS spatial data (256 NYC taxi zones),
extracts node features from the latest zone_hour_features, trains GCN and
GraphSAGE models for node-level risk classification (binary: high_risk or not).
"""

import json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from sqlalchemy import text
import pandas as pd

from src.data.db import engine
from src.graph.gcn_model import GCNRiskPredictor, GraphSAGERiskPredictor
from src.utils.logger import logger

np.random.seed(42)
torch.manual_seed(42)

ARTIFACTS_DIR = Path("models/graph")
METRICS_DIR   = Path("models/metrics")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── 1. Load Zone Features & Build Adjacency Matrix ───────────────────────
def load_zone_graph():
    """Loads zone centroids and builds a proximity-based adjacency matrix."""
    query = """
    SELECT z.zone_id, ST_Y(ST_Centroid(z.geometry)) as lat, ST_X(ST_Centroid(z.geometry)) as lon,
           zhf.incident_count, zhf.severity_score, zhf.precipitation_1h,
           zhf.mobility_density, zhf.road_density, zhf.intersection_count,
           zhf.future_high_risk
    FROM zones z
    LEFT JOIN (
        SELECT DISTINCT ON (zone_id) *
        FROM zone_hour_features
        ORDER BY zone_id, hour_timestamp DESC
    ) zhf ON z.zone_id = zhf.zone_id
    ORDER BY z.zone_id
    """
    df = pd.read_sql_query(text(query), con=engine)
    df = df.fillna(0)
    logger.info("Loaded %d zones for GNN graph.", len(df))

    # Build adjacency matrix from spatial proximity (k-nearest neighbors)
    from scipy.spatial.distance import cdist
    coords = df[["lat", "lon"]].values
    dists = cdist(coords, coords, metric="euclidean")

    K = 8  # each zone connects to 8 nearest neighbors
    N = len(df)
    adj = np.zeros((N, N), dtype=np.float32)

    for i in range(N):
        neighbors = np.argsort(dists[i])[1:K+1]  # exclude self
        for j in neighbors:
            adj[i, j] = 1.0
            adj[j, i] = 1.0  # symmetric

    # Normalize adjacency: D^-0.5 * A * D^-0.5
    adj_self = adj + np.eye(N, dtype=np.float32)
    deg = adj_self.sum(axis=1)
    deg_inv_sqrt = np.diag(1.0 / np.sqrt(np.clip(deg, 1e-8, None)))
    adj_norm = deg_inv_sqrt @ adj_self @ deg_inv_sqrt

    return df, adj_norm


df_zones, adj_norm = load_zone_graph()

# Node feature matrix
FEATURE_COLS = ["incident_count", "severity_score", "precipitation_1h",
                "mobility_density", "road_density", "intersection_count"]
X = df_zones[FEATURE_COLS].values.astype(np.float32)

# Standardize features
X_mean = X.mean(axis=0)
X_std  = X.std(axis=0) + 1e-8
X_scaled = (X - X_mean) / X_std

# Node labels: binary risk classification
y = df_zones["future_high_risk"].values.astype(np.int64)

logger.info("Feature matrix shape: %s, Label distribution: %s",
            X_scaled.shape, dict(zip(*np.unique(y, return_counts=True))))

# Convert to tensors
X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(DEVICE)
y_tensor = torch.tensor(y, dtype=torch.long).to(DEVICE)
adj_tensor = torch.tensor(adj_norm, dtype=torch.float32).to(DEVICE)

# ─── 2. Train/Val/Test Split (node-level, stratified) ──────────────────────
N = len(df_zones)
indices = np.arange(N)
np.random.shuffle(indices)

n_train = int(N * 0.7)
n_val   = int(N * 0.15)

train_mask = torch.zeros(N, dtype=torch.bool)
val_mask   = torch.zeros(N, dtype=torch.bool)
test_mask  = torch.zeros(N, dtype=torch.bool)

train_mask[indices[:n_train]] = True
val_mask[indices[n_train:n_train+n_val]] = True
test_mask[indices[n_train+n_val:]] = True

logger.info("Node split: Train=%d Val=%d Test=%d", train_mask.sum().item(),
            val_mask.sum().item(), test_mask.sum().item())

# ─── 3. Training Utility ───────────────────────────────────────────────────
def train_gnn(model, epochs=80, lr=0.01, model_name="GNN"):
    model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

    # Handle class imbalance
    class_counts = np.bincount(y)
    if len(class_counts) < 2:
        class_counts = np.array([max(class_counts[0], 1), 1])
    weights = torch.tensor([1.0 / max(c, 1) for c in class_counts], dtype=torch.float32).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=weights)

    best_val_acc = 0.0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(X_tensor, adj_tensor)
        loss = criterion(out[train_mask], y_tensor[train_mask])
        loss.backward()
        optimizer.step()

        # Validation
        model.eval()
        with torch.no_grad():
            logits = model(X_tensor, adj_tensor)
            preds = logits.argmax(dim=1)

            val_correct = (preds[val_mask] == y_tensor[val_mask]).sum().item()
            val_total = val_mask.sum().item()
            val_acc = val_correct / val_total if val_total > 0 else 0.0

            if val_acc > best_val_acc:
                best_val_acc = val_acc

        if (epoch + 1) % 20 == 0 or epoch == epochs - 1:
            logger.info("%s Epoch %d/%d Loss=%.4f ValAcc=%.4f",
                        model_name, epoch+1, epochs, loss.item(), val_acc)

    return best_val_acc


def evaluate_gnn(model):
    model.eval()
    with torch.no_grad():
        logits = model(X_tensor, adj_tensor)
        preds = logits.argmax(dim=1)

        test_preds = preds[test_mask].cpu().numpy()
        test_labels = y_tensor[test_mask].cpu().numpy()

    from sklearn.metrics import accuracy_score, precision_recall_fscore_support
    acc = float(accuracy_score(test_labels, test_preds))
    prec, rec, f1, _ = precision_recall_fscore_support(
        test_labels, test_preds, average="binary", zero_division=0
    )
    return {
        "accuracy": acc,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1)
    }


# ─── 4. Train GCN ──────────────────────────────────────────────────────────
logger.info("=== Training GCN Risk Predictor ===")
gcn = GCNRiskPredictor(in_features=len(FEATURE_COLS), hidden_dim=32, num_classes=2)
gcn_best_val = train_gnn(gcn, epochs=80, lr=0.01, model_name="GCN")
gcn_metrics = evaluate_gnn(gcn)
gcn_metrics["model_name"] = "GCN"
gcn_metrics["best_val_acc"] = gcn_best_val

torch.save(gcn.state_dict(), str(ARTIFACTS_DIR / "gcn_risk.pt"))
logger.info("GCN Test Acc=%.4f F1=%.4f", gcn_metrics["accuracy"], gcn_metrics["f1"])

# ─── 5. Train GraphSAGE ────────────────────────────────────────────────────
logger.info("=== Training GraphSAGE Risk Predictor ===")
sage = GraphSAGERiskPredictor(in_features=len(FEATURE_COLS), hidden_dim=32, num_classes=2)
sage_best_val = train_gnn(sage, epochs=80, lr=0.01, model_name="GraphSAGE")
sage_metrics = evaluate_gnn(sage)
sage_metrics["model_name"] = "GraphSAGE"
sage_metrics["best_val_acc"] = sage_best_val

torch.save(sage.state_dict(), str(ARTIFACTS_DIR / "graphsage_risk.pt"))
logger.info("GraphSAGE Test Acc=%.4f F1=%.4f", sage_metrics["accuracy"], sage_metrics["f1"])

# ─── 6. Determine Best & Save Metrics ──────────────────────────────────────
best_model = "GraphSAGE" if sage_metrics["f1"] >= gcn_metrics["f1"] else "GCN"
best_f1 = max(sage_metrics["f1"], gcn_metrics["f1"])

# Save scaler params for inference
scaler_params = {"mean": X_mean.tolist(), "std": X_std.tolist(), "features": FEATURE_COLS}
with open(ARTIFACTS_DIR / "scaler_params.json", "w") as f:
    json.dump(scaler_params, f, indent=2)

metrics = {
    "num_zones": len(df_zones),
    "adjacency_k_neighbors": 8,
    "node_features": FEATURE_COLS,
    "label_distribution": dict(zip(*[a.tolist() for a in np.unique(y, return_counts=True)])),
    "train_nodes": int(train_mask.sum()),
    "val_nodes": int(val_mask.sum()),
    "test_nodes": int(test_mask.sum()),
    "gcn": gcn_metrics,
    "graphsage": sage_metrics,
    "best_model": best_model,
    "best_test_f1": best_f1
}

metrics_path = METRICS_DIR / "gnn_metrics.json"
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)

print("\n=== PHASE H: GNN TRAINING COMPLETE ===")
print(f"Graph          : {len(df_zones)} nodes, K=8 nearest neighbor edges")
print(f"Label dist     : {dict(zip(*[a.tolist() for a in np.unique(y, return_counts=True)]))}")
print(f"GCN            : Test Acc={gcn_metrics['accuracy']:.4f} | F1={gcn_metrics['f1']:.4f}")
print(f"GraphSAGE      : Test Acc={sage_metrics['accuracy']:.4f} | F1={sage_metrics['f1']:.4f}")
print(f"Best Model     : {best_model} (F1={best_f1:.4f})")
print(f"Artifacts      : {ARTIFACTS_DIR}")
print(f"Metrics        : {metrics_path}")
