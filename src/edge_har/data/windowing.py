"""Create fixed-length windows from activity segments."""

from dataclasses import dataclass

import numpy as np

from edge_har.data.types import ActivitySegment


@dataclass
class WindowedData:
    signals: np.ndarray
    labels: np.ndarray
    subject_ids: np.ndarray


def create_windows(
    segments: list[ActivitySegment],
    window_size: int = 128,
    step_size: int = 64,
) -> WindowedData:
    """
    Convert variable-length activity segments into fixed-size windows.

    signals shape:
        (num_windows, window_size, 6)
    """

    windows = []
    labels = []
    subject_ids = []

    for segment in segments:
        signals = segment.signals

        for start in range(
            0,
            len(signals) - window_size + 1,
            step_size,
        ):
            end = start + window_size

            window = signals[start:end]

            windows.append(window)
            labels.append(segment.activity_id)
            subject_ids.append(segment.subject_id)

    if not windows:
        raise ValueError(
            "No windows were created. Check the window size."
        )

    return WindowedData(
        signals=np.stack(windows).astype(np.float32),
        labels=np.asarray(labels, dtype=np.int64),
        subject_ids=np.asarray(
            subject_ids,
            dtype=np.int64,
        ),
    )