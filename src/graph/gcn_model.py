import torch
import torch.nn as nn
import torch.nn.functional as F

class GCNLayer(nn.Module):
    """Simple Graph Convolutional Layer using adjacency matrix normalization."""
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x, adj):
        # x: (N, in_features), adj: (N, N) normalized adjacency matrix
        support = self.linear(x)
        out = torch.spmm(adj, support) if adj.is_sparse else torch.matmul(adj, support)
        return out

class GCNRiskPredictor(nn.Module):
    """Graph Convolutional Network (GCN) for road/intersection risk prediction."""
    
    def __init__(self, in_features: int = 6, hidden_dim: int = 32, num_classes: int = 2):
        super().__init__()
        self.gcn1 = GCNLayer(in_features, hidden_dim)
        self.gcn2 = GCNLayer(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, adj):
        h = F.relu(self.gcn1(x, adj))
        h = F.dropout(h, p=0.2, training=self.training)
        h = F.relu(self.gcn2(h, adj))
        out = self.classifier(h)
        return out

class GraphSAGERiskPredictor(nn.Module):
    """GraphSAGE Inductive Risk Predictor aggregating neighborhood features."""

    def __init__(self, in_features: int = 6, hidden_dim: int = 32, num_classes: int = 2):
        super().__init__()
        self.linear_self = nn.Linear(in_features, hidden_dim)
        self.linear_neigh = nn.Linear(in_features, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, adj):
        # Aggregate neighbor features via mean pooling (adj matrix multiplication)
        neigh_feat = torch.matmul(adj, x)
        h_self = self.linear_self(x)
        h_neigh = self.linear_neigh(neigh_feat)
        h = F.relu(h_self + h_neigh)
        out = self.classifier(h)
        return out
