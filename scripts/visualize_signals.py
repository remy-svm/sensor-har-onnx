"""Create one activity-comparison figure for the README."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from edge_har.data.raw_parser import parse_all_segments


RAW_DATA_DIR = Path("data/raw/HAPT/RawData")

OUTPUT_PATH = Path(
    "reports/figures/activity_comparison.png"
)

SAMPLING_RATE_HZ = 50
MAX_SECONDS = 5

ACTIVITIES_TO_PLOT = [
    "walking",
    "walking_upstairs",
    "sitting",
    "sit_to_stand",
]

def find_longest_segment(
    segments,
    activity_name: str,
):
    matching_segments = [
        segment
        for segment in segments
        if segment.activity_name == activity_name
    ]

    if not matching_segments:
        raise ValueError(
            f"No segment found for {activity_name}."
        )

    return max(
        matching_segments,
        key=lambda segment: segment.num_samples,
    )

def readable_name(activity_name: str) -> str:
    """Convert walking_upstairs into Walking Upstairs."""

    return activity_name.replace(
        "_",
        " ",
    ).title()


def main() -> None:
    """Create and save the activity-comparison figure."""

    segments = parse_all_segments(
        RAW_DATA_DIR
    )

    figure, axes = plt.subplots(
        nrows=len(ACTIVITIES_TO_PLOT),
        ncols=2,
        figsize=(12, 10),
        constrained_layout=True,
    )

    maximum_samples = (
            MAX_SECONDS * SAMPLING_RATE_HZ
    )

    for row, activity_name in enumerate(
            ACTIVITIES_TO_PLOT
    ):
        segment = find_longest_segment(
            segments,
            activity_name,
        )

        signals = segment.signals[
                  :maximum_samples
                  ]

        time_seconds = (
                np.arange(len(signals))
                / SAMPLING_RATE_HZ
        )

        acceleration = np.linalg.norm(
            signals[:, :3],
            axis=1,
        )

        gyroscope = np.linalg.norm(
            signals[:, 3:],
            axis=1,
        )

        axes[row, 0].plot(
            time_seconds,
            acceleration,
            color="tab:blue",
        )

        axes[row, 1].plot(
            time_seconds,
            gyroscope,
            color="tab:orange",
        )

        axes[row, 0].set_title(
            f"{readable_name(activity_name)} — Accelerometer"
        )

        axes[row, 1].set_title(
            f"{readable_name(activity_name)} — Gyroscope"
        )

        for axis in axes[row]:
            axis.set_xlim(
                0,
                time_seconds[-1],
            )

            axis.set_xlabel(
                "Time (seconds)"
            )

            axis.set_ylabel(
                "Magnitude"
            )

            axis.grid(
                alpha=0.25,
            )

    figure.suptitle(
        "Smartphone Sensor Signals by Activity",
        fontsize=16,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        OUTPUT_PATH,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(figure)

    print(f"Figure saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()