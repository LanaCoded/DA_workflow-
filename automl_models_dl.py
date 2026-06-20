"""
AutoML Deep Learning Models - PyTorch Neural Networks
Extended: ViT, DenseNet, Denoising/Sparse AE, TFT, Attention nets, Multi-Label, TabTransformer
All models use consistent BaseNeuralNetwork interface.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from typing import Dict, Any, List, Optional, Tuple, Callable, Type
import warnings
from abc import ABC, abstractmethod
import math

warnings.filterwarnings('ignore')

# ─── Device ───────────────────────────────────────────────────────────────────
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ==================== CUSTOM DATASETS ====================

class TabularDataset(Dataset):
    """Dataset for tabular data."""
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.FloatTensor(X)
        if y.dtype in [np.float32, np.float64]:
            self.y = torch.FloatTensor(y)
        else:
            self.y = torch.LongTensor(y.astype(np.int64))

    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]


class SequenceDataset(Dataset):
    """Dataset for sequential data (3-D: batch × seq × features)."""
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.FloatTensor(X)
        if y.dtype in [np.float32, np.float64]:
            self.y = torch.FloatTensor(y)
        else:
            self.y = torch.LongTensor(y.astype(np.int64))

    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]


class MultilabelDataset(Dataset):
    """Dataset for multi-label classification."""
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y)

    def __len__(self): return len(self.X)
    def __getitem__(self, idx): return self.X[idx], self.y[idx]


# ==================== BASE NEURAL NETWORK ====================

class BaseNeuralNetwork(nn.Module, ABC):
    """Base class for all neural networks."""

    def __init__(self, input_size: int, output_size: int, task_type: str):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.task_type = task_type
        self.device = DEVICE

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pass

    def to_device(self) -> 'BaseNeuralNetwork':
        """Move model to compute device."""
        return self.to(self.device)

    def count_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ==================== TABULAR MODELS ====================

class SimpleMLP(BaseNeuralNetwork):
    """Simple Multi-Layer Perceptron for tabular data."""
    def __init__(self, input_size: int, output_size: int, task_type: str, hidden_dim: int = 128):
        super().__init__(input_size, output_size, task_type)
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_dim), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, output_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DeepMLP(BaseNeuralNetwork):
    """Deep MLP with Batch Normalization and residual skip connections."""
    def __init__(self, input_size: int, output_size: int, task_type: str,
                 hidden_dim: int = 256, n_layers: int = 4, dropout: float = 0.4):
        super().__init__(input_size, output_size, task_type)
        layers: List[nn.Module] = [nn.Linear(input_size, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
        layers.append(nn.Linear(hidden_dim, output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class ResidualMLP(BaseNeuralNetwork):
    """MLP with Residual Connections."""
    def __init__(self, input_size: int, output_size: int, task_type: str,
                 hidden_dim: int = 256, n_blocks: int = 4, dropout: float = 0.3):
        super().__init__(input_size, output_size, task_type)
        self.initial = nn.Linear(input_size, hidden_dim)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim),
                nn.ReLU(), nn.Dropout(dropout)
            ) for _ in range(n_blocks)
        ])
        self.output = nn.Linear(hidden_dim, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.initial(x)
        residual = x
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i % 2 == 1:
                x = x + residual
                residual = x
        return self.output(x)


class AttentionMLP(BaseNeuralNetwork):
    """Attention-Based Binary/Multiclass Network."""
    def __init__(self, input_size: int, output_size: int, task_type: str,
                 hidden_dim: int = 256, n_heads: int = 4, dropout: float = 0.3):
        super().__init__(input_size, output_size, task_type)
        self.proj = nn.Linear(input_size, hidden_dim)
        self.attn = nn.MultiheadAttention(hidden_dim, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        self.head = nn.Linear(hidden_dim, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x).unsqueeze(1)          # (B, 1, H)
        attn_out, _ = self.attn(x, x, x)
        x = self.norm(x + attn_out)
        x = self.norm(x + self.ffn(x))
        return self.head(x.squeeze(1))


class MultiLabelNet(BaseNeuralNetwork):
    """Sigmoid-output network for multi-label classification."""
    def __init__(self, input_size: int, output_size: int, task_type: str,
                 hidden_dim: int = 256, n_layers: int = 3, dropout: float = 0.3):
        super().__init__(input_size, output_size, task_type)
        layers: List[nn.Module] = [
            nn.Linear(input_size, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout)
        ]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
        layers.append(nn.Linear(hidden_dim, output_size))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.network(x))


class TabNet(BaseNeuralNetwork):
    """Simplified TabNet for tabular data."""
    def __init__(self, input_size: int, output_size: int, task_type: str, n_steps: int = 3):
        super().__init__(input_size, output_size, task_type)
        self.n_steps = n_steps
        self.initial = nn.Linear(input_size, input_size)
        self.feature_layers = nn.ModuleList([nn.Linear(input_size, input_size) for _ in range(n_steps)])
        self.mask_layers = nn.ModuleList([nn.Linear(input_size, input_size) for _ in range(n_steps)])
        self.decision_layer = nn.Linear(input_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.initial(x)
        for i in range(self.n_steps):
            mask = torch.sigmoid(self.mask_layers[i](x))
            features = features * mask
            features = self.feature_layers[i](features)
        return self.decision_layer(features)


class FTTransformer(BaseNeuralNetwork):
    """Feature Tokenizer Transformer for tabular data."""
    def __init__(self, input_size: int, output_size: int, task_type: str,
                 d_model: int = 64, n_heads: int = 4, n_layers: int = 3, dropout: float = 0.1):
        super().__init__(input_size, output_size, task_type)
        self.embedding = nn.Linear(1, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=256,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.fc = nn.Linear(d_model * input_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(-1)              # (B, F, 1)
        x = self.embedding(x)            # (B, F, d_model)
        x = self.transformer(x)
        x = x.flatten(1)
        return self.fc(x)


class TabTransformer(BaseNeuralNetwork):
    """TabTransformer — applies Transformer on categorical embeddings, MLP on numerics."""
    def __init__(self, input_size: int, output_size: int, task_type: str,
                 d_model: int = 64, n_heads: int = 4, n_layers: int = 3, dropout: float = 0.1):
        super().__init__(input_size, output_size, task_type)
        # Treat all features as continuous tokens
        self.col_embed = nn.Linear(1, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=256,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.mlp = nn.Sequential(
            nn.Linear(d_model * input_size, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, output_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(-1)              # (B, F, 1)
        x = self.col_embed(x)            # (B, F, d_model)
        x = self.transformer(x)
        return self.mlp(x.flatten(1))


# ==================== CNN MODELS ====================

class SimpleCNN(BaseNeuralNetwork):
    """Simple CNN for image classification (32×32 input)."""
    def __init__(self, input_channels: int, output_size: int, task_type: str):
        super().__init__(input_channels, output_size, task_type)
        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(),
            nn.Linear(256, output_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


class ResNet18(BaseNeuralNetwork):
    """ResNet-18 for image classification (uses torchvision)."""
    def __init__(self, input_channels: int, output_size: int, task_type: str, pretrained: bool = False):
        super().__init__(input_channels, output_size, task_type)
        try:
            from torchvision import models
            weights = 'IMAGENET1K_V1' if pretrained else None
            self.backbone = models.resnet18(weights=weights)
            self.backbone.fc = nn.Linear(512, output_size)
        except ImportError:
            # Fallback: use SimpleCNN
            self.backbone = SimpleCNN(input_channels, output_size, task_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class DenseNet121(BaseNeuralNetwork):
    """DenseNet-121 for image classification."""
    def __init__(self, input_channels: int, output_size: int, task_type: str, pretrained: bool = False):
        super().__init__(input_channels, output_size, task_type)
        try:
            from torchvision import models
            weights = 'IMAGENET1K_V1' if pretrained else None
            self.backbone = models.densenet121(weights=weights)
            self.backbone.classifier = nn.Linear(1024, output_size)
        except ImportError:
            self.backbone = SimpleCNN(input_channels, output_size, task_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class EfficientNetB0(BaseNeuralNetwork):
    """EfficientNet-B0 for image classification."""
    def __init__(self, input_channels: int, output_size: int, task_type: str, pretrained: bool = False):
        super().__init__(input_channels, output_size, task_type)
        try:
            from torchvision import models
            weights = 'IMAGENET1K_V1' if pretrained else None
            self.backbone = models.efficientnet_b0(weights=weights)
            self.backbone.classifier[1] = nn.Linear(1280, output_size)
        except ImportError:
            self.backbone = SimpleCNN(input_channels, output_size, task_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class VisionTransformer(BaseNeuralNetwork):
    """Vision Transformer (ViT) for image classification."""
    def __init__(self, input_channels: int, output_size: int, task_type: str, pretrained: bool = False,
                 image_size: int = 32, patch_size: int = 4, d_model: int = 128,
                 n_heads: int = 4, n_layers: int = 4, dropout: float = 0.1):
        super().__init__(input_channels, output_size, task_type)
        n_patches = (image_size // patch_size) ** 2
        patch_dim = input_channels * patch_size * patch_size

        self.patch_size = patch_size
        self.patch_embed = nn.Linear(patch_dim, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, d_model))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, output_size)

        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        p = self.patch_size
        x = x.reshape(B, C, H // p, p, W // p, p)
        x = x.permute(0, 2, 4, 1, 3, 5).flatten(1, 2).flatten(2)  # (B, n_patches, C*p*p)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        x = self._patchify(x)
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1) + self.pos_embed
        x = self.norm(self.transformer(x))
        return self.head(x[:, 0])


# ==================== RNN & LSTM MODELS ====================

class SimpleRNN(BaseNeuralNetwork):
    """Simple RNN for sequential data."""
    def __init__(self, input_size: int, output_size: int, task_type: str,
                 hidden_dim: int = 128, n_layers: int = 2, dropout: float = 0.3):
        super().__init__(input_size, output_size, task_type)
        self.rnn = nn.RNN(input_size, hidden_dim, num_layers=n_layers,
                          batch_first=True, dropout=dropout if n_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, hidden = self.rnn(x)
        return self.fc(hidden[-1])


class LSTMNet(BaseNeuralNetwork):
    """LSTM network for sequential data."""
    def __init__(self, input_size: int, output_size: int, task_type: str,
                 hidden_dim: int = 128, n_layers: int = 2, dropout: float = 0.3):
        super().__init__(input_size, output_size, task_type)
        self.lstm = nn.LSTM(input_size, hidden_dim, num_layers=n_layers,
                            batch_first=True, dropout=dropout if n_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(x)
        return self.fc(hidden[-1])


class StackedLSTM(BaseNeuralNetwork):
    """Deep Stacked LSTM."""
    def __init__(self, input_size: int, output_size: int, task_type: str,
                 hidden_dim: int = 256, n_layers: int = 4, dropout: float = 0.4):
        super().__init__(input_size, output_size, task_type)
        self.lstm = nn.LSTM(input_size, hidden_dim, num_layers=n_layers,
                            batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc = nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Linear(hidden_dim // 2, output_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(x)
        return self.fc(self.norm(hidden[-1]))


class BiLSTMNet(BaseNeuralNetwork):
    """Bidirectional LSTM for sequential data."""
    def __init__(self, input_size: int, output_size: int, task_type: str,
                 hidden_dim: int = 128, n_layers: int = 2, dropout: float = 0.3):
        super().__init__(input_size, output_size, task_type)
        self.bilstm = nn.LSTM(input_size, hidden_dim, num_layers=n_layers,
                              batch_first=True, dropout=dropout if n_layers > 1 else 0,
                              bidirectional=True)
        self.fc = nn.Linear(hidden_dim * 2, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.bilstm(x)
        x = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return self.fc(x)


class GRUNet(BaseNeuralNetwork):
    """GRU network for sequential data."""
    def __init__(self, input_size: int, output_size: int, task_type: str,
                 hidden_dim: int = 128, n_layers: int = 2, dropout: float = 0.3):
        super().__init__(input_size, output_size, task_type)
        self.gru = nn.GRU(input_size, hidden_dim, num_layers=n_layers,
                          batch_first=True, dropout=dropout if n_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, hidden = self.gru(x)
        return self.fc(hidden[-1])


# ==================== TRANSFORMER MODELS ====================

class TransformerEncoder(BaseNeuralNetwork):
    """Transformer Encoder for sequential / time-series data."""
    def __init__(self, input_size: int, output_size: int, task_type: str,
                 d_model: int = 128, n_heads: int = 4, n_layers: int = 3,
                 dim_ff: int = 512, dropout: float = 0.1):
        super().__init__(input_size, output_size, task_type)
        self.embedding = nn.Linear(input_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(d_model, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)
        x = self.transformer(x)
        x = self.pool(x.transpose(1, 2)).squeeze(-1)
        return self.fc(x)


class TransformerDecoder(BaseNeuralNetwork):
    """Transformer Decoder for seq2seq / generative tasks."""
    def __init__(self, input_size: int, output_size: int, task_type: str,
                 d_model: int = 128, n_heads: int = 4, n_layers: int = 3, dropout: float = 0.1):
        super().__init__(input_size, output_size, task_type)
        self.embedding = nn.Linear(input_size, d_model)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=512,
            dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerDecoder(decoder_layer, num_layers=n_layers)
        self.fc = nn.Linear(d_model, output_size)

    def forward(self, x: torch.Tensor, memory: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.embedding(x)
        if memory is None:
            memory = x
        x = self.transformer(x, memory)
        return self.fc(x)


class TemporalFusionTransformer(BaseNeuralNetwork):
    """Simplified Temporal Fusion Transformer (TFT) for time-series forecasting."""
    def __init__(self, input_size: int, output_size: int, task_type: str,
                 d_model: int = 64, n_heads: int = 4, n_layers: int = 2,
                 dropout: float = 0.1):
        super().__init__(input_size, output_size, task_type)
        # Variable Selection Network (simplified)
        self.vsn = nn.Sequential(
            nn.Linear(input_size, d_model), nn.ELU(),
            nn.Linear(d_model, input_size), nn.Sigmoid()
        )
        self.proj = nn.Linear(input_size, d_model)

        # Gated Residual Network
        self.grn = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ELU(), nn.Dropout(dropout),
            nn.Linear(d_model, d_model), nn.Sigmoid()
        )

        # Temporal self-attention
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=dropout, batch_first=True
        )
        self.temporal_attn = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        weights = self.vsn(x)
        x = x * weights
        x = self.proj(x)
        x = x + self.grn(x)
        x = self.norm(self.temporal_attn(x))
        return self.fc(x[:, -1, :])  # last time step


# ==================== AUTOENCODER MODELS ====================

class Autoencoder(BaseNeuralNetwork):
    """Basic Autoencoder for representation learning / anomaly detection."""
    def __init__(self, input_size: int, output_size: int, task_type: str,
                 latent_dim: int = 32):
        super().__init__(input_size, output_size, task_type)
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, input_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class DenoisingAutoencoder(BaseNeuralNetwork):
    """Denoising Autoencoder — adds noise during training."""
    def __init__(self, input_size: int, output_size: int, task_type: str,
                 latent_dim: int = 32, noise_std: float = 0.1):
        super().__init__(input_size, output_size, task_type)
        self.noise_std = noise_std
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, latent_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64), nn.ReLU(),
            nn.Linear(64, 128), nn.ReLU(),
            nn.Linear(128, input_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.noise_std > 0:
            x_noisy = x + torch.randn_like(x) * self.noise_std
        else:
            x_noisy = x
        return self.decoder(self.encoder(x_noisy))


class SparseAutoencoder(BaseNeuralNetwork):
    """Sparse Autoencoder with L1 penalty on activations."""
    def __init__(self, input_size: int, output_size: int, task_type: str,
                 latent_dim: int = 64, sparsity_lambda: float = 1e-4):
        super().__init__(input_size, output_size, task_type)
        self.sparsity_lambda = sparsity_lambda
        self.encoder = nn.Sequential(
            nn.Linear(input_size, 128), nn.ReLU(),
            nn.Linear(128, latent_dim), nn.ReLU()    # ReLU -> sparse
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128), nn.ReLU(),
            nn.Linear(128, input_size)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._latent = self.encoder(x)
        return self.decoder(self._latent)

    def sparsity_loss(self) -> torch.Tensor:
        """L1 sparsity regularization on latent activations."""
        if hasattr(self, '_latent'):
            return self.sparsity_lambda * self._latent.abs().mean()
        return torch.tensor(0.0)


class VariationalAutoencoder(BaseNeuralNetwork):
    """Variational Autoencoder (VAE)."""
    def __init__(self, input_size: int, output_size: int, task_type: str,
                 latent_dim: int = 32):
        super().__init__(input_size, output_size, task_type)
        self.encoder = nn.Sequential(nn.Linear(input_size, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU())
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, input_size))

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decoder(z), mu, logvar

    def loss(self, recon: torch.Tensor, x: torch.Tensor,
             mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        recon_loss = F.mse_loss(recon, x, reduction='sum')
        kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + kld


# ==================== MODEL FACTORY ====================

class DLModelFactory:
    """Unified factory for creating all deep learning models."""

    TABULAR_MODELS: Dict[str, Type[BaseNeuralNetwork]] = {
        'simple_mlp': SimpleMLP,
        'deep_mlp': DeepMLP,
        'residual_mlp': ResidualMLP,
        'attention_mlp': AttentionMLP,
        'multilabel_net': MultiLabelNet,
        'tabnet': TabNet,
        'ft_transformer': FTTransformer,
        'tab_transformer': TabTransformer,
    }

    CNN_MODELS: Dict[str, Type[BaseNeuralNetwork]] = {
        'simple_cnn': SimpleCNN,
        'resnet18': ResNet18,
        'densenet121': DenseNet121,
        'efficientnet_b0': EfficientNetB0,
        'vit': VisionTransformer,
    }

    RNN_MODELS: Dict[str, Type[BaseNeuralNetwork]] = {
        'simple_rnn': SimpleRNN,
        'lstm': LSTMNet,
        'stacked_lstm': StackedLSTM,
        'bilstm': BiLSTMNet,
        'gru': GRUNet,
    }

    TRANSFORMER_MODELS: Dict[str, Type[BaseNeuralNetwork]] = {
        'transformer_encoder': TransformerEncoder,
        'transformer_decoder': TransformerDecoder,
        'tft': TemporalFusionTransformer,
    }

    AUTOENCODER_MODELS: Dict[str, Type[BaseNeuralNetwork]] = {
        'autoencoder': Autoencoder,
        'denoising_autoencoder': DenoisingAutoencoder,
        'sparse_autoencoder': SparseAutoencoder,
        'vae': VariationalAutoencoder,
    }

    @classmethod
    def _all_models(cls) -> Dict[str, Type[BaseNeuralNetwork]]:
        return {
            **cls.TABULAR_MODELS, **cls.CNN_MODELS,
            **cls.RNN_MODELS, **cls.TRANSFORMER_MODELS,
            **cls.AUTOENCODER_MODELS
        }

    @classmethod
    def create_model(cls, model_type: str, input_size: int, output_size: int,
                     task_type: str, **kwargs) -> BaseNeuralNetwork:
        """Create a deep learning model by name."""
        all_models = cls._all_models()
        if model_type not in all_models:
            raise ValueError(f"Unknown model type: '{model_type}'. Available: {list(all_models.keys())}")
        return all_models[model_type](input_size, output_size, task_type, **kwargs)

    @classmethod
    def list_models(cls) -> Dict[str, List[str]]:
        """List all available models by category."""
        return {
            'tabular': list(cls.TABULAR_MODELS.keys()),
            'cnn': list(cls.CNN_MODELS.keys()),
            'rnn': list(cls.RNN_MODELS.keys()),
            'transformer': list(cls.TRANSFORMER_MODELS.keys()),
            'autoencoder': list(cls.AUTOENCODER_MODELS.keys()),
        }


# ==================== LOSS FUNCTIONS ====================

def get_loss_function(task_type: str, n_classes: int = 2) -> nn.Module:
    """Return appropriate loss function for a given task."""
    if task_type == 'regression':
        return nn.MSELoss()
    elif task_type == 'binary_classification':
        return nn.BCEWithLogitsLoss()
    elif task_type in ['multiclass_classification', 'computer_vision', 'nlp']:
        return nn.CrossEntropyLoss()
    elif task_type == 'multilabel_classification':
        return nn.BCELoss()
    elif task_type in ['timeseries_forecasting', 'autoencoder']:
        return nn.MSELoss()
    else:
        return nn.MSELoss()


def get_output_activation(task_type: str) -> Optional[Callable]:
    """Return appropriate output activation for inference."""
    if task_type == 'binary_classification':
        return torch.sigmoid
    elif task_type == 'multiclass_classification':
        return lambda x: torch.softmax(x, dim=-1)
    elif task_type == 'multilabel_classification':
        return torch.sigmoid
    return None
