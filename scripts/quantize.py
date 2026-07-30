"""Create a statically quantized INT8 ONNX model."""

from pathlib import Path

import numpy as np
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)


FP32_MODEL_PATH = Path("artifacts/models/cnn1d.onnx")
INT8_MODEL_PATH = Path("artifacts/models/cnn1d_int8.onnx")
CALIBRATION_DATA_PATH = Path("data/processed/train.npz")
NUM_CALIBRATION_WINDOWS = 500


class HARCalibrationReader(CalibrationDataReader):
    """Supply representative normalized windows to the quantizer."""

    def __init__(self, data_path: Path, limit: int) -> None:
        data = np.load(data_path)
        signals = data["signals"][:limit].astype(np.float32)
        self._iterator = iter(
            {"signals": signals[index : index + 1]}
            for index in range(len(signals))
        )

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iterator, None)


def main() -> None:
    """Quantize convolution and linear operations to INT8."""

    if not FP32_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Export the FP32 model first: python scripts/export_onnx.py"
        )

    INT8_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    quantize_static(
        model_input=str(FP32_MODEL_PATH),
        model_output=str(INT8_MODEL_PATH),
        calibration_data_reader=HARCalibrationReader(
            CALIBRATION_DATA_PATH,
            NUM_CALIBRATION_WINDOWS,
        ),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
    )

    print(f"INT8 ONNX model saved to: {INT8_MODEL_PATH}")


if __name__ == "__main__":
    main()
