import torch
import torch.nn as nn
from torchvision import models

class DisasterTransferModel(nn.Module):
    """Transfer learning model based on ResNet-50 or EfficientNet-B3 pre-trained on ImageNet."""

    def __init__(self, architecture: str = "resnet50", num_classes: int = 2):
        super().__init__()
        self.architecture = architecture
        
        if architecture == "resnet50":
            base = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
            in_features = base.fc.in_features
            base.fc = nn.Identity()
            self.backbone = base
            self.classifier = nn.Linear(in_features, num_classes)
        elif architecture == "efficientnet":
            base = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)
            in_features = base.classifier[1].in_features
            base.classifier = nn.Identity()
            self.backbone = base
            self.classifier = nn.Linear(in_features, num_classes)
        else:
            raise ValueError(f"Unsupported architecture '{architecture}'")

    def forward(self, x):
        features = self.backbone(x)
        logits = self.classifier(features)
        return logits
