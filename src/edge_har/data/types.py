"""Structured data types used by the HAPT pipeline."""

from dataclasses import dataclass

import numpy as np

from edge_har.data.constants import SAMPLING_RATE_HZ


@dataclass
class RawRecording:
    """
    One complete accelerometer and gyroscope recording.

    signals shape:
        (num_samples, 6)

    columns:
        acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z
    """

    experiment_id: int
    subject_id: int
    signals: np.ndarray

    @property
    def num_samples(self) -> int:
        """Number of sensor samples."""

        return self.signals.shape[0]

    @property
    def duration_seconds(self) -> float:
        """Recording duration in seconds."""

        return self.num_samples / SAMPLING_RATE_HZ


@dataclass
class ActivitySegment:
    """One labeled activity segment from a recording."""

    segment_id: str
    experiment_id: int
    subject_id: int
    activity_id: int
    activity_name: str
    start_index: int
    end_index: int
    signals: np.ndarray

    @property
    def num_samples(self) -> int:
        """Number of samples in the segment."""

        return self.signals.shape[0]

    @property
    def duration_seconds(self) -> float:
        """Segment duration in seconds."""

        return self.num_samples / SAMPLING_RATE_HZ