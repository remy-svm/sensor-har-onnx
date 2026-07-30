"""Evaluation utilities for trained HAR models."""

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from torch import nn
from torch.utils.data import DataLoader


def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run inference and return the true and predicted labels.
    """

    model = model.to(device)
    model.eval()

    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for signals, labels in data_loader:
            signals = signals.to(device)

            logits = model(signals)

            predictions = logits.argmax(
                dim=1
            )

            all_labels.append(
                labels.numpy()
            )

            all_predictions.append(
                predictions.cpu().numpy()
            )

    true_labels = np.concatenate(
        all_labels
    )

    predicted_labels = np.concatenate(
        all_predictions
    )

    return true_labels, predicted_labels


def print_evaluation_results(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
    class_names: list[str],
) -> None:
    """
    Print accuracy, macro F1, classification report,
    and confusion matrix.
    """

    accuracy = accuracy_score(
        true_labels,
        predicted_labels,
    )

    macro_f1 = f1_score(
        true_labels,
        predicted_labels,
        average="macro",
    )

    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Test macro F1: {macro_f1:.4f}")

    print("\nClassification report:")

    print(
        classification_report(
            true_labels,
            predicted_labels,
            target_names=class_names,
            digits=4,
            zero_division=0,
        )
    )

    print("Confusion matrix:")

    matrix = confusion_matrix(
        true_labels,
        predicted_labels,
    )

    print(matrix)