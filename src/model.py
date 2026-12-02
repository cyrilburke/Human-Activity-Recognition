"""Six-class HAR classifiers sharing (batch, time, channels) inputs."""
import torch
from torch import nn

from src.dataset import NUM_CHANNELS, NUM_CLASSES, WINDOW_SIZE


class HARModel(nn.Module):
    def __init__(self, input_mean=0.0, input_std=1.0):
        super().__init__()
        mean = torch.as_tensor(input_mean, dtype=torch.float32).flatten()
        std = torch.as_tensor(input_std, dtype=torch.float32).flatten()
        if (mean.numel() not in (1, NUM_CHANNELS) or std.numel() not in (1, NUM_CHANNELS)
                or not torch.isfinite(mean).all() or not torch.isfinite(std).all()
                or (std <= 0).any()):
            raise ValueError("Input statistics must be finite scalars or nine values; std must be positive")
        self.register_buffer("input_mean", mean.expand(NUM_CHANNELS).clone())
        self.register_buffer("input_std", std.expand(NUM_CHANNELS).clone())

    def normalize(self, x):
        if x.ndim != 3 or x.shape[1:] != (WINDOW_SIZE, NUM_CHANNELS):
            raise ValueError("Expected x with shape (batch, 128, 9)")
        return (x - self.input_mean) / self.input_std


class MajorityClassModel(HARModel):
    """Training-label majority reference for independently classified windows."""
    def __init__(self, majority_class=0, **kwargs):
        super().__init__(**kwargs)
        if not 0 <= majority_class < NUM_CLASSES:
            raise ValueError("majority_class must be in 0..5")
        self.register_buffer("majority_class", torch.tensor(majority_class, dtype=torch.long))

    def forward(self, x):
        self.normalize(x)
        # Finite logits keep cross-entropy defined for the baseline.
        scores = torch.zeros(NUM_CLASSES, device=x.device, dtype=x.dtype)
        scores[self.majority_class] = 1.0
        return scores.expand(len(x), -1)


class SmallCNN(HARModel):
    """Temporal 1D convolutions followed by pooled six-class logits."""
    def __init__(self, hidden_channels=32, kernel_size=5, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.network = nn.Sequential(
            nn.Conv1d(NUM_CHANNELS, hidden_channels, kernel_size, padding=kernel_size // 2),
            nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(hidden_channels, hidden_channels * 2, kernel_size, padding=kernel_size // 2),
            nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Dropout(dropout), nn.Linear(hidden_channels * 2, NUM_CLASSES))

    def forward(self, x):
        return self.network(self.normalize(x).transpose(1, 2))


class LSTMModel(HARModel):
    """Read each nine-channel timestep and classify the final hidden state."""
    def __init__(self, hidden_size=32, num_layers=1, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.lstm = nn.LSTM(NUM_CHANNELS, hidden_size, num_layers=num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.readout = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, NUM_CLASSES))

    def forward(self, x):
        _, (hidden, _) = self.lstm(self.normalize(x))
        return self.readout(hidden[-1])


class LSTM_CNN(HARModel):
    """Preserve the original hybrid order: LSTM sequence, then temporal CNN."""
    def __init__(self, hidden_size=32, num_layers=1, kernel_size=5, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.lstm = nn.LSTM(NUM_CHANNELS, hidden_size, num_layers=num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.cnn = nn.Sequential(
            nn.Conv1d(hidden_size, hidden_size * 2, kernel_size, padding=kernel_size // 2),
            nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(hidden_size * 2, hidden_size * 4, kernel_size, padding=kernel_size // 2),
            nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(hidden_size * 4, NUM_CLASSES))

    def forward(self, x):
        sequence, _ = self.lstm(self.normalize(x))
        return self.cnn(sequence.transpose(1, 2))


def build_model(model_type, *, hidden_channels=32, input_mean=0.0, input_std=1.0,
                kernel_size=5, dropout=0.1, num_layers=1, majority_class=0):
    if hidden_channels <= 0 or num_layers <= 0 or kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError("Hidden size/layers must be positive and kernel_size must be positive and odd")
    options = {"input_mean": input_mean, "input_std": input_std}
    if model_type == "majority":
        return MajorityClassModel(majority_class=majority_class, **options)
    if model_type == "small_cnn":
        return SmallCNN(hidden_channels, kernel_size, dropout, **options)
    if model_type == "lstm":
        return LSTMModel(hidden_channels, num_layers, dropout, **options)
    if model_type in ("lstm_cnn", "cnn-lstm"):
        return LSTM_CNN(hidden_channels, num_layers, kernel_size, dropout, **options)
    raise ValueError(f"Unknown HAR model type: {model_type}")
