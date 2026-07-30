"""Export the trained CNN1D model to ONNX."""

from pathlib import Path

import torch

from edge_har.models import CNN1D


MODEL_PATH = Path("artifacts/models/cnn1d.pt")
ONNX_PATH = Path("artifacts/models/cnn1d.onnx")

NUM_CHANNELS = 6
NUM_CLASSES = 12
WINDOW_SIZE = 128


def main() -> None:
    """Load the trained model and export it to ONNX."""

    # 1. Recreate the model architecture.
    model = CNN1D(
        num_channels=NUM_CHANNELS,
        num_classes=NUM_CLASSES,
    )

    # 2. Load the trained parameters.
    state_dict = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(state_dict)

    # 3. Put the model in evaluation mode.
    model.eval()

    # 4. Create the output directory if necessary.
    ONNX_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 5. Create an example input with the expected shape:
    #    (batch_size, window_size, num_channels)
    example_input = torch.randn(
        1,
        WINDOW_SIZE,
        NUM_CHANNELS,
        dtype=torch.float32,
    )

    # 6. Export the model.
    torch.onnx.export(
        model,
        example_input,
        ONNX_PATH,
        input_names=["signals"],
        output_names=["logits"],
        dynamic_axes={
            "signals": {
                0: "batch_size",
            },
            "logits": {
                0: "batch_size",
            },
        },
        opset_version=17,
        do_constant_folding=True,
    )

    print(f"ONNX model saved to: {ONNX_PATH}")


if __name__ == "__main__":
    main()