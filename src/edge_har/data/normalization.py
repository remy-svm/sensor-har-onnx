"""Normalize sensor windows using training-set statistics."""

from dataclasses import dataclass

import numpy as np


@dataclass
class NormalizationStats:
    """Mean and standard deviation for each sensor channel."""

    mean: np.ndarray
    std: np.ndarray


def fit_normalizer(
    train_windows: np.ndarray,
) -> NormalizationStats:
    """
    Calculate normalization statistics from training windows only.

    Expected input shape:
        (num_windows, window_size, num_channels)

    For HAPT:
        (num_windows, 128, 6)
    """

    if train_windows.ndim != 3:
        raise ValueError(
            "Expected train_windows to have shape "
            "(num_windows, window_size, num_channels)."
        )

    mean = train_windows.mean(
        axis=(0, 1),
        keepdims=True,
    )

    std = train_windows.std(
        axis=(0, 1),
        keepdims=True,
    )

    # Prevent division by zero if a channel has no variation.
    std = np.where(std == 0, 1.0, std)

    return NormalizationStats(
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
    )


def normalize_windows(
    windows: np.ndarray,
    stats: NormalizationStats,
) -> np.ndarray:
    """
    Standardize sensor windows using previously fitted statistics.

    Formula:
        normalized = (windows - mean) / std
    """

    normalized = (
        windows - stats.mean
    ) / stats.std

    return normalized.astype(
        np.float32
    )