"""Train and evaluate the baseline CNN1D model."""

from pathlib import Path

import torch

from edge_har.data.constants import ACTIVITY_NAMES
from edge_har.models import CNN1D
from edge_har.training.evaluate import (
    evaluate_model,
    print_evaluation_results,
)
from edge_har.training.train import (
    create_data_loader,
    train_model,
)


PROCESSED_DATA_DIR = Path("data/processed")
MODEL_PATH = Path("artifacts/models/cnn1d.pt")

BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

NUM_CHANNELS = 6
NUM_CLASSES = 12
SEED = 42


def get_device() -> torch.device:
    """Choose the best available device."""

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def main() -> None:
    """Train, reload the best checkpoint, and test the model."""

    torch.manual_seed(SEED)

    device = get_device()
    print(f"Using device: {device}")

    train_loader = create_data_loader(
        data_path=PROCESSED_DATA_DIR / "train.npz",
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    validation_loader = create_data_loader(
        data_path=PROCESSED_DATA_DIR / "validation.npz",
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    test_loader = create_data_loader(
        data_path=PROCESSED_DATA_DIR / "test.npz",
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = CNN1D(
        num_channels=NUM_CHANNELS,
        num_classes=NUM_CLASSES,
    )

    train_model(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        model_path=MODEL_PATH,
        device=device,
    )

    best_model = CNN1D(
        num_channels=NUM_CHANNELS,
        num_classes=NUM_CLASSES,
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True,
    )

    best_model.load_state_dict(state_dict)

    true_labels, predicted_labels = evaluate_model(
        model=best_model,
        data_loader=test_loader,
        device=device,
    )

    class_names = [
        ACTIVITY_NAMES[activity_id]
        for activity_id in sorted(ACTIVITY_NAMES)
    ]

    print_evaluation_results(
        true_labels=true_labels,
        predicted_labels=predicted_labels,
        class_names=class_names,
    )


if __name__ == "__main__":
    main()