"""One-dimensional CNN for human activity recognition."""

import torch
from torch import nn


class CNN1D(nn.Module):
    def __init__(
        self,
        num_channels: int = 6,
        num_classes: int = 12,
    ) -> None:
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(
                in_channels=num_channels,
                out_channels=64,
                kernel_size=5,
                padding=2,
            ),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            nn.Conv1d(
                in_channels=64,
                out_channels=128,
                kernel_size=5,
                padding=2,
            ),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )

        self.classifier = nn.Linear(
            128,
            num_classes,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Input shape:
            (batch_size, window_size, 6)

        Output shape:
            (batch_size, num_classes)
        """

        x = x.transpose(1, 2)
        x = self.features(x)
        x = x.squeeze(-1)
        return self.classifier(x)