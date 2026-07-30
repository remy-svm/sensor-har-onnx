"""ONNX Runtime predictor for human activity recognition."""

from pathlib import Path

import numpy as np
import onnxruntime as ort

from edge_har.data.constants import ACTIVITY_NAMES


class HARPredictor:
    """Predict activities from fixed-size sensor windows."""

    def __init__(
        self,
        model_path: Path,
        normalization_path: Path,
    ) -> None:
        # Load the exported ONNX model.
        self.session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )

        # Get the model's input name, such as "signals".
        self.input_name = (
            self.session.get_inputs()[0].name
        )

        # Load the mean and standard deviation learned
        # from the training set.
        stats = np.load(normalization_path)

        self.mean = stats["mean"].astype(
            np.float32
        )

        self.std = stats["std"].astype(
            np.float32
        )

    def predict(
        self,
        window: np.ndarray,
    ) -> dict[str, object]:
        """
        Predict the activity for one sensor window.

        Parameters
        ----------
        window:
            Sensor array with shape (128, 6).

        Returns
        -------
        dict
            Predicted activity ID, activity name,
            and class probabilities.
        """

        if window.ndim != 2:
            raise ValueError(
                "Expected window shape "
                "(window_size, num_channels)."
            )

        if window.shape[1] != 6:
            raise ValueError(
                "Expected six sensor channels, "
                f"but received shape {window.shape}."
            )

        # Convert to float32 because the ONNX model
        # expects float32 input.
        window = window.astype(
            np.float32
        )

        # Add the batch dimension:
        # (128, 6) -> (1, 128, 6)
        batch = np.expand_dims(
            window,
            axis=0,
        )

        # Normalize using training-set statistics.
        batch = (
            batch - self.mean
        ) / self.std

        # Run the ONNX model.
        outputs = self.session.run(
            None,
            {
                self.input_name: batch,
            },
        )

        # The first model output contains the logits.
        logits = outputs[0][0]

        probabilities = self._softmax(
            logits
        )

        # The model predicts class indices 0–11.
        class_index = int(
            np.argmax(probabilities)
        )

        # HAPT activity IDs are 1–12.
        activity_id = class_index + 1

        return {
            "activity_id": activity_id,
            "activity_name": ACTIVITY_NAMES[
                activity_id
            ],
            "confidence": float(
                probabilities[class_index]
            ),
            "probabilities": probabilities,
        }

    @staticmethod
    def _softmax(
        logits: np.ndarray,
    ) -> np.ndarray:
        """Convert logits into probabilities."""

        shifted_logits = (
            logits - np.max(logits)
        )

        exponentials = np.exp(
            shifted_logits
        )

        return (
            exponentials
            / exponentials.sum()
        ).astype(np.float32)