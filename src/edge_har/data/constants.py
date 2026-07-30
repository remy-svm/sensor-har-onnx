"""Constants used by the HAPT data-processing pipeline."""

from typing import Final

SAMPLING_RATE_HZ: Final[int] = 50

NUM_SENSOR_CHANNELS: Final[int] = 6

SENSOR_COLUMNS: Final[tuple[str, ...]] = (
    "acc_x",
    "acc_y",
    "acc_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
)

LABEL_COLUMNS: Final[tuple[str, ...]] = (
    "experiment_id",
    "subject_id",
    "activity_id",
    "start_index",
    "end_index",
)

ACTIVITY_NAMES: Final[dict[int, str]] = {
    1: "walking",
    2: "walking_upstairs",
    3: "walking_downstairs",
    4: "sitting",
    5: "standing",
    6: "laying",
    7: "stand_to_sit",
    8: "sit_to_stand",
    9: "sit_to_lie",
    10: "lie_to_sit",
    11: "stand_to_lie",
    12: "lie_to_stand",
}

NUM_ACTIVITIES: Final[int] = len(ACTIVITY_NAMES)

VALID_ACTIVITY_IDS: Final[frozenset[int]] = frozenset(ACTIVITY_NAMES)