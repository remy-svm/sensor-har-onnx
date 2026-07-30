"""Training utilities for the HAR model."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import (
    DataLoader,
    TensorDataset,
)


def create_data_loader(
    data_path: Path,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """Load an NPZ file and create a PyTorch DataLoader."""

    data = np.load(data_path)

    signals = torch.from_numpy(
        data["signals"]
    ).float()

    labels = torch.from_numpy(
        data["labels"]
    ).long()

    dataset = TensorDataset(
        signals,
        labels,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
    )


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    loss_function: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    """Train the model for one epoch."""

    model.train()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for signals, labels in data_loader:
        signals = signals.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        logits = model(signals)

        loss = loss_function(
            logits,
            labels,
        )

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        predictions = logits.argmax(
            dim=1
        )

        total_correct += (
            predictions == labels
        ).sum().item()

        total_examples += batch_size

    average_loss = (
        total_loss / total_examples
    )

    accuracy = (
        total_correct / total_examples
    )

    return average_loss, accuracy


def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    loss_function: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Evaluate the model without updating its parameters."""

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    with torch.no_grad():
        for signals, labels in data_loader:
            signals = signals.to(device)
            labels = labels.to(device)

            logits = model(signals)

            loss = loss_function(
                logits,
                labels,
            )

            batch_size = labels.size(0)

            total_loss += (
                loss.item() * batch_size
            )

            predictions = logits.argmax(
                dim=1
            )

            total_correct += (
                predictions == labels
            ).sum().item()

            total_examples += batch_size

    average_loss = (
        total_loss / total_examples
    )

    accuracy = (
        total_correct / total_examples
    )

    return average_loss, accuracy


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    model_path: Path,
    device: torch.device,
) -> None:
    """Train the model and save the best validation checkpoint."""

    model = model.to(device)

    loss_function = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_validation_loss = float("inf")

    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = (
            train_one_epoch(
                model=model,
                data_loader=train_loader,
                loss_function=loss_function,
                optimizer=optimizer,
                device=device,
            )
        )

        validation_loss, validation_accuracy = (
            evaluate_model(
                model=model,
                data_loader=validation_loader,
                loss_function=loss_function,
                device=device,
            )
        )

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train loss: {train_loss:.4f} | "
            f"train accuracy: {train_accuracy:.4f} | "
            f"validation loss: {validation_loss:.4f} | "
            f"validation accuracy: "
            f"{validation_accuracy:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = (
                validation_loss
            )

            torch.save(
                model.state_dict(),
                model_path,
            )

            print(
                f"Saved best model to {model_path}"
            )