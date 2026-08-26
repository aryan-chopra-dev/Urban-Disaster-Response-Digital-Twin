import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from typing import Tuple
from src.forecasting.base import BaseForecaster
from src.utils.logger import logger


class PyTorchLSTM(nn.Module):
    """Deep Learning LSTM Neural Network architecture for time series demand forecasting."""
    def __init__(self, input_size: int = 1, hidden_size: int = 64, num_layers: int = 2, output_size: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

class LSTMForecaster(BaseForecaster):
    """PyTorch LSTM Forecaster wrapper class."""

    def __init__(self, seq_length: int = 24, hidden_size: int = 64, num_layers: int = 2, epochs: int = 15):
        super().__init__(model_name="PyTorch_LSTM")
        self.seq_length = seq_length
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.epochs = epochs
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = PyTorchLSTM(input_size=1, hidden_size=hidden_size, num_layers=num_layers, output_size=1).to(self.device)

    def _create_sequences(self, data: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for i in range(len(data) - self.seq_length):
            x = data[i:(i + self.seq_length)]
            y = data[i + self.seq_length]
            xs.append(x)
            ys.append(y)
        return torch.tensor(np.array(xs), dtype=torch.float32).unsqueeze(-1), torch.tensor(np.array(ys), dtype=torch.float32).unsqueeze(-1)

    def fit(self, series: pd.Series, **kwargs) -> None:
        logger.info("Training PyTorch LSTM model for %d epochs...", self.epochs)
        values = series.values.astype(np.float32)
        if len(values) <= self.seq_length:
            logger.warning("Series length shorter than seq_length for LSTM.")
            return

        # MinMax scaling
        self.min_val = float(values.min())
        self.max_val = float(values.max())
        denom = (self.max_val - self.min_val) if self.max_val != self.min_val else 1.0
        scaled_values = (values - self.min_val) / denom

        X, y = self._create_sequences(scaled_values)
        dataset = TensorDataset(X, y)
        loader = DataLoader(dataset, batch_size=32, shuffle=True)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)
        criterion = nn.MSELoss()

        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0.0
            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()
                out = self.model(batch_x)
                loss = criterion(out, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            if (epoch + 1) % 5 == 0 or epoch == self.epochs - 1:
                logger.info("LSTM Epoch %d/%d Loss: %.6f", epoch + 1, self.epochs, total_loss / len(loader))

        self.last_scaled_sequence = scaled_values[-self.seq_length:]
        self.is_fitted = True
        logger.info("LSTM training completed.")

    def predict(self, horizon: int) -> pd.Series:
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before predicting.")
            
        self.model.eval()
        preds = []
        curr_seq = torch.tensor(self.last_scaled_sequence, dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(self.device)

        denom = (self.max_val - self.min_val) if self.max_val != self.min_val else 1.0

        with torch.no_grad():
            for _ in range(horizon):
                out = self.model(curr_seq)
                next_val = out.item()
                preds.append(next_val * denom + self.min_val)

                # Shift sequence
                next_tensor = out.unsqueeze(1)
                curr_seq = torch.cat((curr_seq[:, 1:, :], next_tensor), dim=1)

        return pd.Series(preds)
