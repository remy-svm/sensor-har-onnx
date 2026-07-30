"""Parse raw HAPT accelerometer and gyroscope recordings."""

from pathlib import Path

import numpy as np
import pandas as pd

from edge_har.data.constants import ACTIVITY_NAMES, LABEL_COLUMNS
from edge_har.data.types import ActivitySegment, RawRecording


def read_labels(labels_path: Path) -> pd.DataFrame:
    """Read the HAPT labels file."""

    if not labels_path.is_file():
        raise FileNotFoundError(
            f"Labels file not found: {labels_path}"
        )

    labels = pd.read_csv(
        labels_path,
        sep=r"\s+",
        header=None,
        names=LABEL_COLUMNS,
    )

    if labels.empty:
        raise ValueError("The labels file is empty.")

    return labels


def read_sensor_file(path: Path) -> np.ndarray:
    """
    Read one three-axis accelerometer or gyroscope file.

    Returns an array with shape (num_samples, 3).
    """

    if not path.is_file():
        raise FileNotFoundError(
            f"Sensor file not found: {path}"
        )

    signal = np.loadtxt(
        path,
        dtype=np.float32,
    )

    if signal.ndim == 1:
        signal = signal.reshape(1, -1)

    if signal.shape[1] != 3:
        raise ValueError(
            f"Expected three sensor columns in {path}, "
            f"but got shape {signal.shape}."
        )

    return signal


def build_sensor_paths(
    raw_data_dir: Path,
    experiment_id: int,
    subject_id: int,
) -> tuple[Path, Path]:
    """Build accelerometer and gyroscope file paths."""

    acc_path = raw_data_dir / (
        f"acc_exp{experiment_id:02d}_"
        f"user{subject_id:02d}.txt"
    )

    gyro_path = raw_data_dir / (
        f"gyro_exp{experiment_id:02d}_"
        f"user{subject_id:02d}.txt"
    )

    return acc_path, gyro_path


def load_recording(
    raw_data_dir: Path,
    experiment_id: int,
    subject_id: int,
) -> RawRecording:
    """Load and combine accelerometer and gyroscope data."""

    acc_path, gyro_path = build_sensor_paths(
        raw_data_dir,
        experiment_id,
        subject_id,
    )

    accelerometer = read_sensor_file(acc_path)
    gyroscope = read_sensor_file(gyro_path)

    if len(accelerometer) != len(gyroscope):
        raise ValueError(
            "Accelerometer and gyroscope files have "
            "different numbers of samples."
        )

    signals = np.concatenate(
        [accelerometer, gyroscope],
        axis=1,
    )

    return RawRecording(
        experiment_id=experiment_id,
        subject_id=subject_id,
        signals=signals,
    )


def extract_segment(
    recording: RawRecording,
    activity_id: int,
    start_index: int,
    end_index: int,
) -> ActivitySegment:
    """
    Extract one labeled activity segment.

    HAPT indices are one-based and the end index is inclusive.
    Python slices are zero-based and the end index is exclusive.
    """

    python_start = start_index - 1
    python_end = end_index

    if python_end > recording.num_samples:
        raise ValueError(
            f"Label ends at sample {end_index}, "
            f"but the recording has only "
            f"{recording.num_samples} samples."
        )

    signals = recording.signals[
        python_start:python_end
    ].copy()

    segment_id = (
        f"exp{recording.experiment_id:02d}_"
        f"user{recording.subject_id:02d}_"
        f"activity{activity_id:02d}_"
        f"{start_index}_{end_index}"
    )

    return ActivitySegment(
        segment_id=segment_id,
        experiment_id=recording.experiment_id,
        subject_id=recording.subject_id,
        activity_id=activity_id,
        activity_name=ACTIVITY_NAMES[activity_id],
        start_index=python_start,
        end_index=python_end,
        signals=signals,
    )


def parse_all_segments(
    raw_data_dir: Path,
) -> list[ActivitySegment]:
    """Load every recording and extract its labeled segments."""

    labels = read_labels(
        raw_data_dir / "labels.txt"
    )

    segments = []

    grouped_labels = labels.groupby(
        ["experiment_id", "subject_id"]
    )

    for (
        experiment_id,
        subject_id,
    ), recording_labels in grouped_labels:

        recording = load_recording(
            raw_data_dir,
            int(experiment_id),
            int(subject_id),
        )

        for row in recording_labels.itertuples(
            index=False
        ):
            segment = extract_segment(
                recording=recording,
                activity_id=int(row.activity_id),
                start_index=int(row.start_index),
                end_index=int(row.end_index),
            )

            segments.append(segment)

    return segments