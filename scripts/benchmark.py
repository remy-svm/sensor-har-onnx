"""Compare FP32 and INT8 ONNX models on CPU."""

import json
import time
from pathlib import Path

import mlflow
import numpy as np
import onnxruntime as ort
from sklearn.metrics import accuracy_score


TEST_DATA_PATH = Path("data/processed/test.npz")
FP32_MODEL_PATH = Path("artifacts/models/cnn1d.onnx")
INT8_MODEL_PATH = Path("artifacts/models/cnn1d_int8.onnx")
REPORT_PATH = Path("artifacts/benchmark_results.json")
WARMUP_RUNS = 20
MEASURED_RUNS = 200


def create_session(model_path: Path) -> ort.InferenceSession:
    """Create a single-threaded CPU session for an edge-like benchmark."""

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1

    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def benchmark_model(
    model_path: Path,
    signals: np.ndarray,
    labels: np.ndarray,
) -> dict[str, float]:
    """Measure file size, single-window latency, and test accuracy."""

    session = create_session(model_path)
    input_name = session.get_inputs()[0].name

    predictions = []
    for start in range(0, len(signals), 128):
        batch = signals[start : start + 128]
        logits = session.run(None, {input_name: batch})[0]
        predictions.extend(np.argmax(logits, axis=1))

    sample = signals[:1]
    for _ in range(WARMUP_RUNS):
        session.run(None, {input_name: sample})

    latencies_ms = []
    for _ in range(MEASURED_RUNS):
        start = time.perf_counter()
        session.run(None, {input_name: sample})
        latencies_ms.append((time.perf_counter() - start) * 1000)

    return {
        "size_mb": model_path.stat().st_size / (1024 * 1024),
        "latency_mean_ms": float(np.mean(latencies_ms)),
        "latency_p95_ms": float(np.percentile(latencies_ms, 95)),
        "accuracy": float(accuracy_score(labels, predictions)),
    }


def main() -> None:
    """Benchmark both models, print results, and record them with MLflow."""

    data = np.load(TEST_DATA_PATH)
    signals = data["signals"].astype(np.float32)
    labels = data["labels"]

    results = {
        "fp32": benchmark_model(FP32_MODEL_PATH, signals, labels),
        "int8": benchmark_model(INT8_MODEL_PATH, signals, labels),
    }
    results["comparison"] = {
        "size_change_percent": 100
         * (
            results["int8"]["size_mb"]
            / results["fp32"]["size_mb"]
            - 1
         ),
        "speedup": (
            results["fp32"]["latency_mean_ms"]
            / results["int8"]["latency_mean_ms"]
        ),
        "accuracy_change": (
            results["int8"]["accuracy"]
            - results["fp32"]["accuracy"]
        ),
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("edge-har")
    with mlflow.start_run(run_name="onnx-fp32-vs-int8"):
        mlflow.log_params(
            {
                "execution_provider": "CPUExecutionProvider",
                "warmup_runs": WARMUP_RUNS,
                "measured_runs": MEASURED_RUNS,
                "batch_size": 1,
            }
        )
        for model_name in ("fp32", "int8"):
            for metric_name, value in results[model_name].items():
                mlflow.log_metric(f"{model_name}_{metric_name}", value)
        for metric_name, value in results["comparison"].items():
            mlflow.log_metric(metric_name, value)
        mlflow.log_artifact(str(REPORT_PATH))

    print(f"Benchmark report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
