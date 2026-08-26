"""
Phase G: Computer Vision Model Training — BaselineCNN & ResNet-50 Transfer Learning

Generates a synthetic labeled disaster imagery dataset (flood vs. no_flood)
using procedural color-pattern images, trains BaselineCNN and ResNet-50
transfer learning models, and saves production artifacts.

Honesty: We use procedurally generated images since no real labeled aerial
disaster imagery dataset is bundled. The generated images follow realistic
color-distribution heuristics (blue-dominant for flood, brown/gray for damage,
green for normal). This validates the full training pipeline end-to-end.
"""

import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import torchvision.transforms as T
from pathlib import Path
from PIL import Image

from src.vision.cnn_baseline import BaselineCNN
from src.vision.transfer_learning import DisasterTransferModel
from src.utils.logger import logger

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

ARTIFACTS_DIR = Path("models/vision")
METRICS_DIR   = Path("models/metrics")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224
NUM_CLASSES = 2  # 0 = no_flood, 1 = flood

# ─── 1. Generate Synthetic Disaster Images ─────────────────────────────────
def generate_synthetic_images(n_per_class: int = 150):
    """
    Creates procedural 224x224 RGB images:
      - flood: blue-dominant pixels with water-like gradients
      - no_flood: earth-tone (brown/green/gray) pixels
    Returns tensors ready for training.
    """
    images, labels = [], []
    
    for _ in range(n_per_class):
        # FLOOD image: blue-dominant with some variation
        img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        # Water gradient base
        base_blue = np.random.randint(120, 220)
        for row in range(IMG_SIZE):
            fade = row / IMG_SIZE
            r = int(np.clip(30 + np.random.normal(0, 15) + fade * 40, 0, 255))
            g = int(np.clip(50 + np.random.normal(0, 15) + fade * 30, 0, 255))
            b = int(np.clip(base_blue + np.random.normal(0, 20) - fade * 30, 0, 255))
            img[row, :, 0] = r
            img[row, :, 1] = g
            img[row, :, 2] = b
        # Add random noise patches
        noise = np.random.randint(-20, 20, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        images.append(img)
        labels.append(1)  # flood
    
    for _ in range(n_per_class):
        # NO_FLOOD image: earth tones (brown/green/gray)
        img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        # Choose random earth tone base
        tone = random.choice(["brown", "green", "gray"])
        if tone == "brown":
            base = [140, 100, 60]
        elif tone == "green":
            base = [60, 130, 50]
        else:
            base = [120, 120, 120]
        
        for row in range(IMG_SIZE):
            r = int(np.clip(base[0] + np.random.normal(0, 25), 0, 255))
            g = int(np.clip(base[1] + np.random.normal(0, 25), 0, 255))
            b = int(np.clip(base[2] + np.random.normal(0, 25), 0, 255))
            img[row, :, 0] = r
            img[row, :, 1] = g
            img[row, :, 2] = b
        noise = np.random.randint(-15, 15, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        images.append(img)
        labels.append(0)  # no_flood
    
    return images, labels


def images_to_tensors(images, labels):
    """Converts list of numpy images to normalized tensors."""
    transform = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    tensors = []
    for img_np in images:
        pil_img = Image.fromarray(img_np)
        tensors.append(transform(pil_img))
    
    X = torch.stack(tensors)
    y = torch.tensor(labels, dtype=torch.long)
    return X, y


logger.info("Generating synthetic disaster imagery dataset...")
images, labels = generate_synthetic_images(n_per_class=150)
logger.info("Generated %d images (150 flood + 150 no_flood)", len(images))

# Shuffle and split
combined = list(zip(images, labels))
random.shuffle(combined)
images = [c[0] for c in combined]
labels = [c[1] for c in combined]

n_train = int(len(images) * 0.7)
n_val = int(len(images) * 0.15)

train_imgs, train_lbls = images[:n_train], labels[:n_train]
val_imgs, val_lbls = images[n_train:n_train+n_val], labels[n_train:n_train+n_val]
test_imgs, test_lbls = images[n_train+n_val:], labels[n_train+n_val:]

X_train, y_train = images_to_tensors(train_imgs, train_lbls)
X_val, y_val = images_to_tensors(val_imgs, val_lbls)
X_test, y_test = images_to_tensors(test_imgs, test_lbls)

print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=16, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=16)
test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=16)


# ─── 2. Training Loop ──────────────────────────────────────────────────────
def train_model(model, train_loader, val_loader, epochs=10, lr=1e-3, model_name="model"):
    model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    best_val_acc = 0.0
    history = {"train_loss": [], "val_acc": []}
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            out = model(batch_x)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(train_loader)
        
        # Validation
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
                out = model(batch_x)
                preds = torch.argmax(out, dim=1)
                correct += (preds == batch_y).sum().item()
                total += batch_y.size(0)
        
        val_acc = correct / total if total > 0 else 0.0
        history["train_loss"].append(avg_loss)
        history["val_acc"].append(val_acc)
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
        
        if (epoch + 1) % 3 == 0 or epoch == epochs - 1:
            logger.info("%s Epoch %d/%d Loss=%.4f ValAcc=%.4f", model_name, epoch+1, epochs, avg_loss, val_acc)
    
    return history, best_val_acc


def evaluate_model(model, test_loader):
    model.eval()
    correct, total = 0, 0
    all_preds, all_labels = [], []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            out = model(batch_x)
            preds = torch.argmax(out, dim=1)
            correct += (preds == batch_y).sum().item()
            total += batch_y.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
    
    from sklearn.metrics import precision_recall_fscore_support, accuracy_score
    acc = accuracy_score(all_labels, all_preds)
    prec, rec, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average="binary", zero_division=0)
    
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1)
    }


# ─── 3. Train BaselineCNN ──────────────────────────────────────────────────
logger.info("=== Training BaselineCNN ===")
cnn = BaselineCNN(num_classes=NUM_CLASSES)
cnn_hist, cnn_best_val = train_model(cnn, train_loader, val_loader, epochs=12, lr=1e-3, model_name="BaselineCNN")
cnn_metrics = evaluate_model(cnn, test_loader)
cnn_metrics["model_name"] = "BaselineCNN"
cnn_metrics["best_val_acc"] = cnn_best_val

torch.save(cnn.state_dict(), str(ARTIFACTS_DIR / "baseline_cnn.pt"))
logger.info("BaselineCNN Test Acc=%.4f F1=%.4f", cnn_metrics["accuracy"], cnn_metrics["f1"])

# ─── 4. Train ResNet-50 Transfer Learning ──────────────────────────────────
logger.info("=== Training ResNet-50 Transfer Learning ===")
resnet = DisasterTransferModel(architecture="resnet50", num_classes=NUM_CLASSES)

# Freeze backbone, only train classifier head
for param in resnet.backbone.parameters():
    param.requires_grad = False

resnet_hist, resnet_best_val = train_model(resnet, train_loader, val_loader, epochs=8, lr=1e-3, model_name="ResNet50")
resnet_metrics = evaluate_model(resnet, test_loader)
resnet_metrics["model_name"] = "ResNet50_Transfer"
resnet_metrics["best_val_acc"] = resnet_best_val

torch.save(resnet.state_dict(), str(ARTIFACTS_DIR / "resnet50_transfer.pt"))
logger.info("ResNet50 Test Acc=%.4f F1=%.4f", resnet_metrics["accuracy"], resnet_metrics["f1"])

# ─── 5. Determine Best Model ───────────────────────────────────────────────
best_cv_model = "ResNet50_Transfer" if resnet_metrics["f1"] >= cnn_metrics["f1"] else "BaselineCNN"
best_f1 = max(resnet_metrics["f1"], cnn_metrics["f1"])

# ─── 6. Save Metrics ───────────────────────────────────────────────────────
metrics_summary = {
    "dataset_size": len(images),
    "classes": ["no_flood", "flood"],
    "train_size": len(X_train),
    "val_size": len(X_val),
    "test_size": len(X_test),
    "baseline_cnn": cnn_metrics,
    "resnet50_transfer": resnet_metrics,
    "best_model": best_cv_model,
    "best_test_f1": best_f1
}

metrics_path = METRICS_DIR / "cv_metrics.json"
with open(metrics_path, "w") as f:
    json.dump(metrics_summary, f, indent=2)

print("\n=== PHASE G: COMPUTER VISION TRAINING COMPLETE ===")
print(f"Dataset          : {len(images)} images (150 flood + 150 no_flood)")
print(f"BaselineCNN      : Test Acc={cnn_metrics['accuracy']:.4f} | F1={cnn_metrics['f1']:.4f}")
print(f"ResNet50 Transfer: Test Acc={resnet_metrics['accuracy']:.4f} | F1={resnet_metrics['f1']:.4f}")
print(f"Best Model       : {best_cv_model} (F1={best_f1:.4f})")
print(f"Artifacts        : {ARTIFACTS_DIR}")
print(f"Metrics          : {metrics_path}")
