"""Models used."""
from __future__ import annotations
import torch
from torch import nn
import math

class PersistenceModel(nn.Module):
    """Repeat the most recently observed SST map for each forecast day."""
    def __init__(self, forecast_days: int = 3):
        super().__init__(); self.forecast_days = forecast_days
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4: raise ValueError("Expected x with shape (batch, time, latitude, longitude)")
        return x[:, -1:, :, :].repeat(1, self.forecast_days, 1, 1)

class SmallCNN(nn.Module):
    """Compact spatial model that predicts corrections to persistence."""
    def __init__(self, hidden_channels=32, forecast_days=3, input_mean=0.0, input_std=1.0):
        super().__init__()
        if input_std <= 0: raise ValueError("input_std must be positive")
        self.forecast_days, self.hidden_channels = forecast_days, hidden_channels
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
        self.register_buffer("input_std", torch.tensor(float(input_std)))
        self.network = nn.Sequential(
            nn.Conv2d(14, hidden_channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1), nn.ReLU(),
            nn.Conv2d(hidden_channels, forecast_days, 1),
        )
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 14: raise ValueError("Expected x with shape (batch, 14, latitude, longitude)")
        correction = self.network((x - self.input_mean) / self.input_std) * self.input_std
        persistence = x[:, -1:, :, :].repeat(1, self.forecast_days, 1, 1)
        return persistence + correction

class LSTMModel(nn.Module):
    """LSTM over flattened daily maps that predicts corrections to persistence."""
    def __init__(self, hidden_size=32, forecast_days=3, grid_shape=(12, 14), input_mean=0.0, input_std=1.0):
        super().__init__()
        if input_std <= 0: raise ValueError("input_std must be positive")
        self.forecast_days, self.grid_shape = forecast_days, grid_shape
        cells = grid_shape[0] * grid_shape[1]
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
        self.register_buffer("input_std", torch.tensor(float(input_std)))
        self.lstm = nn.LSTM(input_size=cells, hidden_size=hidden_size, batch_first=True)
        self.readout = nn.Linear(hidden_size, forecast_days * cells)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sequence = ((x - self.input_mean) / self.input_std).flatten(start_dim=2)   # (batch, 14, 168)
        _, (final_hidden, _) = self.lstm(sequence)                                  # final_hidden[-1]: (batch, hidden_size)
        correction = self.readout(final_hidden[-1]).reshape(x.shape[0], self.forecast_days, *self.grid_shape) * self.input_std
        persistence = x[:, -1:, :, :].repeat(1, self.forecast_days, 1, 1)
        return persistence + correction   
        
class LSTM_CNN(nn.Module):
    def __init__(self, hidden_size=32, num_layers=1, forecast_days=3, grid_shape=(12,14), input_mean=0.0, input_std=1.0):
        super(LSTM_CNN, self).__init__()
        if input_std <= 0: raise ValueError("input_std must be positive")
        self.forecast_days, self.grid_shape = forecast_days, grid_shape
        cells = grid_shape[0] * grid_shape[1]
        self.register_buffer("input_mean", torch.tensor(float(input_mean)))
        self.register_buffer("input_std", torch.tensor(float(input_std)))
        self.lstm = nn.LSTM(input_size=cells, hidden_size=hidden_size, num_layers=num_layers, batch_first=True)
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=hidden_size, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            #flatten
            nn.Flatten(),
            nn.LazyLinear(out_features=256),
            nn.ReLU(),
            nn.Linear(in_features=256, out_features=forecast_days * cells)
        )

    def forward(self, x):
        out, _ = self.lstm(((x - self.input_mean) / self.input_std).flatten(start_dim=2))
        out = out.permute(0, 2, 1)
        out = self.cnn(out)
        out = out.reshape(x.shape[0], self.forecast_days, *self.grid_shape)
        return x[:, -1:, :, :] + out * self.input_std

def build_model(model_type: str, *, hidden_channels=32, input_mean=0.0, input_std=1.0, kernel_size=3, dropout=0.1, num_layers=2, dim_feedforward=128) -> nn.Module:
    if model_type == "persistence": return PersistenceModel()
    if model_type == "small_cnn":
        return SmallCNN(hidden_channels=hidden_channels, input_mean=input_mean, input_std=input_std)
    if model_type == "lstm":
        return LSTMModel(hidden_size=hidden_channels, input_mean=input_mean, input_std=input_std)
    if model_type == "cnn-lstm":
        return LSTM_CNN(hidden_size=hidden_channels, input_mean=input_mean, input_std=input_std)
    raise ValueError(f"Unknown model type: {model_type}")