"""Prepare the HAPT dataset for model training."""

from pathlib import Path

import numpy as np

from edge_har.data.normalization import (
    fit_normalizer,
    normalize_windows,
)
from edge_har.data.raw_parser import parse_all_segments
from edge_har.data.splitting import (
    create_subject_split,
    save_subject_split,
    split_segments,
)
from edge_har.data.windowing import create_windows


RAW_DATA_DIR = Path("data/raw/HAPT/RawData")
OUTPUT_DIR = Path("data/processed")

WINDOW_SIZE = 128
STEP_SIZE = 64
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15
SEED = 42


def main() -> None:
    """Run the complete data-preparation pipeline."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 1. Parse raw recordings into labeled activity segments.
    print("Parsing raw data...")

    segments = parse_all_segments(
        RAW_DATA_DIR
    )

    # 2. Assign whole subjects to train, validation, and test.
    subject_ids = [
        segment.subject_id
        for segment in segments
    ]

    subject_split = create_subject_split(
        subject_ids=subject_ids,
        validation_fraction=VALIDATION_FRACTION,
        test_fraction=TEST_FRACTION,
        seed=SEED,
    )

    save_subject_split(
        subject_split,
        OUTPUT_DIR / "subject_split.json",
    )

    # 3. Separate segments according to subject assignment.
    segment_splits = split_segments(
        segments,
        subject_split,
    )

    # 4. Create fixed-size sensor windows.
    print("Creating windows...")

    train_data = create_windows(
        segment_splits["train"],
        window_size=WINDOW_SIZE,
        step_size=STEP_SIZE,
    )

    validation_data = create_windows(
        segment_splits["validation"],
        window_size=WINDOW_SIZE,
        step_size=STEP_SIZE,
    )

    test_data = create_windows(
        segment_splits["test"],
        window_size=WINDOW_SIZE,
        step_size=STEP_SIZE,
    )

    # 5. Fit normalization using training data only.
    stats = fit_normalizer(
        train_data.signals
    )

    # 6. Normalize all splits with the training statistics.
    train_signals = normalize_windows(
        train_data.signals,
        stats,
    )

    validation_signals = normalize_windows(
        validation_data.signals,
        stats,
    )

    test_signals = normalize_windows(
        test_data.signals,
        stats,
    )

    # 7. Convert activity IDs 1–12 into class labels 0–11.
    train_labels = train_data.labels - 1
    validation_labels = validation_data.labels - 1
    test_labels = test_data.labels - 1

    # 8. Save processed arrays.
    np.savez_compressed(
        OUTPUT_DIR / "train.npz",
        signals=train_signals,
        labels=train_labels,
        subject_ids=train_data.subject_ids,
    )

    np.savez_compressed(
        OUTPUT_DIR / "validation.npz",
        signals=validation_signals,
        labels=validation_labels,
        subject_ids=validation_data.subject_ids,
    )

    np.savez_compressed(
        OUTPUT_DIR / "test.npz",
        signals=test_signals,
        labels=test_labels,
        subject_ids=test_data.subject_ids,
    )

    # Save normalization statistics for inference.
    np.savez(
        OUTPUT_DIR / "normalization_stats.npz",
        mean=stats.mean,
        std=stats.std,
    )

    print(f"Activity segments: {len(segments)}")
    print(f"Training windows: {len(train_labels)}")
    print(f"Validation windows: {len(validation_labels)}")
    print(f"Test windows: {len(test_labels)}")
    print(f"Processed data saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()



