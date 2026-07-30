"""Subject-wise train, validation, and test splitting."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from edge_har.data.types import ActivitySegment


@dataclass
class SubjectSplit:
    train_subjects: list[int]
    validation_subjects: list[int]
    test_subjects: list[int]


def create_subject_split(
    subject_ids: list[int],
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> SubjectSplit:
    """Randomly assign whole subjects to train, validation, and test."""

    unique_subjects = np.array(
        sorted(set(subject_ids))
    )

    if len(unique_subjects) < 3:
        raise ValueError(
            "At least three subjects are required."
        )

    rng = np.random.default_rng(seed)
    shuffled_subjects = rng.permutation(
        unique_subjects
    )

    num_subjects = len(shuffled_subjects)

    num_validation = max(
        1,
        round(num_subjects * validation_fraction),
    )

    num_test = max(
        1,
        round(num_subjects * test_fraction),
    )

    num_train = (
        num_subjects
        - num_validation
        - num_test
    )

    if num_train < 1:
        raise ValueError(
            "There are no subjects left for training."
        )

    test_subjects = shuffled_subjects[:num_test]

    validation_subjects = shuffled_subjects[
        num_test:num_test + num_validation
    ]

    train_subjects = shuffled_subjects[
        num_test + num_validation:
    ]

    return SubjectSplit(
        train_subjects=train_subjects.tolist(),
        validation_subjects=validation_subjects.tolist(),
        test_subjects=test_subjects.tolist(),
    )


def get_split_name(
    subject_id: int,
    split: SubjectSplit,
) -> str:
    """Find which split contains a subject."""

    if subject_id in split.train_subjects:
        return "train"

    if subject_id in split.validation_subjects:
        return "validation"

    if subject_id in split.test_subjects:
        return "test"

    raise ValueError(
        f"Subject {subject_id} is not in any split."
    )


def split_segments(
    segments: list[ActivitySegment],
    split: SubjectSplit,
) -> dict[str, list[ActivitySegment]]:
    """Separate activity segments into train, validation, and test."""

    result = {
        "train": [],
        "validation": [],
        "test": [],
    }

    for segment in segments:
        split_name = get_split_name(
            segment.subject_id,
            split,
        )

        result[split_name].append(segment)

    return result


def save_subject_split(
    split: SubjectSplit,
    output_path: Path,
) -> None:
    """Save the subject assignments as JSON."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = {
        "train_subjects": split.train_subjects,
        "validation_subjects": split.validation_subjects,
        "test_subjects": split.test_subjects,
    }

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(data, file, indent=2)


def load_subject_split(
    input_path: Path,
) -> SubjectSplit:
    """Load subject assignments from JSON."""

    with input_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    return SubjectSplit(
        train_subjects=data["train_subjects"],
        validation_subjects=data[
            "validation_subjects"
        ],
        test_subjects=data["test_subjects"],
    )