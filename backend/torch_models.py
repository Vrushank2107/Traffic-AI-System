from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def _resnet50_backbone() -> nn.Module:
    """
    Returns a ResNet50 backbone without the final classification layer.
    Output shape: (N, 2048, 1, 1)
    """
    resnet = models.resnet50(weights=None)
    backbone = nn.Sequential(*list(resnet.children())[:-1])
    return backbone


class BinaryCnnLstm(nn.Module):
    """
    Architecture inferred from `best_binary_model.pth` state_dict keys:
    - cnn_base: ResNet50 backbone (children[:-1])
    - lstm: input_size=2048, hidden_size=128 (single-layer)
    - batch_norm over hidden features (128)
    - fc1: 128 -> 128
    - fc2: 128 -> 2
    """

    def __init__(self, num_classes: int = 2, hidden_size: int = 128):
        super().__init__()
        self.cnn_base = _resnet50_backbone()
        self.lstm = nn.LSTM(input_size=2048, hidden_size=hidden_size, batch_first=True)
        self.batch_norm = nn.BatchNorm1d(hidden_size)
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, T, C, H, W)
        n, t, c, h, w = x.shape
        x = x.view(n * t, c, h, w)
        feats = self.cnn_base(x)  # (N*T, 2048, 1, 1)
        feats = feats.view(n, t, 2048)  # (N, T, 2048)

        out, _ = self.lstm(feats)  # (N, T, hidden)
        last = out[:, -1, :]  # (N, hidden)
        last = self.batch_norm(last)
        last = self.relu(self.fc1(last))
        logits = self.fc2(last)  # (N, 2)
        return logits


class AccidentTypesCnnLstm(nn.Module):
    """
    Architecture inferred from `best_accident_types_model.pth` state_dict keys:
    - cnn_base: ResNet50 backbone (children[:-1])
    - lstm: input_size=2048, hidden_size=64 (single-layer)
    - classifier: Sequential with Linear/ReLU/Dropout blocks:
        64 -> 512 -> 256 -> num_classes (8)
    """

    def __init__(self, num_classes: int = 8, hidden_size: int = 64, dropout: float = 0.3):
        super().__init__()
        self.cnn_base = _resnet50_backbone()
        self.lstm = nn.LSTM(input_size=2048, hidden_size=hidden_size, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, T, C, H, W)
        n, t, c, h, w = x.shape
        x = x.view(n * t, c, h, w)
        feats = self.cnn_base(x)  # (N*T, 2048, 1, 1)
        feats = feats.view(n, t, 2048)  # (N, T, 2048)

        out, _ = self.lstm(feats)  # (N, T, hidden)
        last = out[:, -1, :]  # (N, hidden)
        logits = self.classifier(last)  # (N, num_classes)
        return logits

