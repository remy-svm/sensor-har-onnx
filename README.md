# Smartphone Human Activity Recognition

## Project Overview

This project classifies human activities and postural transitions (HAPT) using smartphone accelerometer and
gyroscope signals. A 1D CNN is trained in PyTorch and converted to ONNX for CPU inference. 
INT8 quantization is used to reduce the model size, and the FP32 and INT8 models are compared by accuracy, size, and inference speed. The project also uses FastAPI, Docker, and MLflow for deployment and experiment tracking.




## Project Pipeline

Raw HAPT Sensor Data → Parse Accelerometer, Gyroscope, and Activity Labels → 
Subject-Wise Train, Validation, and Test Split → Create Fixed Sensor Windows (128 × 6) 
→ Normalize Using Training-Set Statistics → Train and Evaluate a PyTorch 1D CNN
        → Export the Trained Model to ONNX
→ Apply INT8 Quantization
→ Compare FP32 and INT8 Accuracy, Size, and Latency
→ Run CPU Inference with ONNX Runtime
     → Serve Predictions with FastAPI
→ Package the API with Docker
→ Track Benchmark Results with MLflow




## Dataset

This project uses the Smartphone-Based Recognition of Human Activities and Postural Transitions (HAPT) dataset. It contains recordings from 30 volunteers who wore a Samsung Galaxy S II smartphone on their waist while performing different activities. The phone recorded three-axis acceleration and three-axis angular velocity at 50 Hz.

Each recording is identified by an experiment ID and a subject ID. The corresponding accelerometer and gyroscope files are:

acc_expXX_userYY.txt \
gyro_expXX_userYY.txt

Every sample contains six sensor values:

acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z

The dataset contains six basic activities and six postural transitions:

- Basic activities: walking, walking upstairs, walking downstairs, sitting, standing, and laying

- Postural transitions: stand-to-sit, sit-to-stand, sit-to-lie, lie-to-sit, stand-to-lie, and lie-to-stand

The labels.txt file identifies the labeled activity segments. Each row contains:

experiment_id, subject_id, activity_id, start_index, end_index

The start and end indices specify where an activity occurs within a sensor recording.



## Sensor Visualization

![Activity comparison](reports/figures/activity_comparison.png)


The figure shows representative accelerometer and gyroscope magnitude 
signals for selected activities. Walking activities produce repeated motion patterns, 
sitting remains relatively stable, and sit-to-stand appears as a shorter burst of movement. 
These examples illustrate how different activities produce distinguishable 
patterns in smartphone sensor data.




## Data Processing

The accelerometer and gyroscope files from each experiment and subject are combined 
into a six-channel sensor recording. The label file provides the activity ID and the 
start and end sample indices for every labeled activity. These indices are used to extract 
each activity segment from the corresponding recording.

Subjects are divided into training, validation, and test sets to prevent data 
from the same person from appearing in multiple splits. Each activity segment is 
then divided into overlapping windows with shape (128, 6). The sensor channels are 
normalized using means and standard deviations calculated from the training data only.

## 1D CNN Model


The classifier is a one-dimensional convolutional neural network implemented in PyTorch. It receives a batch of sensor windows with shape:
(batch size, 128 time samples, 6 sensor channels)

Before convolution, the input is transposed to:
(batch size, 6 sensor channels, 128 time samples)
This allows Conv1d to apply filters across time while treating the six sensor measurements as input channels.
The network architecture is:

```text
Input: (batch, 128, 6)
        ↓
Transpose: (batch, 6, 128)
        ↓
Conv1d: 6 → 64 channels, kernel size 5
        ↓
ReLU
        ↓
MaxPool1d: pool size 2
        ↓
Conv1d: 64 → 128 channels, kernel size 5
        ↓
ReLU
        ↓
Adaptive Average Pooling
        ↓
Linear layer: 128 → 12 class scores
```
The model produces 12 logits, one for each activity class. The class with the highest logit 
is selected as the predicted activity.
The model is trained with cross-entropy loss and the AdamW optimizer. Validation data is used 
to select the best checkpoint, and the final model is evaluated on subjects that were not used 
during training.



## Model Performance

The best model checkpoint was evaluated on the held-out test set containing **1,514 sensor windows**.

### Overall Results

| Metric            |  Score |
| ----------------- | -----: |
| Accuracy          | 94.12% |
| Macro Precision   | 90.61% |
| Macro Recall      | 85.22% |
| Macro F1-score    | 84.39% |
| Weighted F1-score | 93.98% |

### Per-Class Results

| Activity           | Precision | Recall | F1-score | Support |
| ------------------ | --------: | -----: | -------: | ------: |
| Walking            |    0.9873 | 1.0000 |   0.9936 |     233 |
| Walking Upstairs   |    0.9952 | 0.9904 |   0.9928 |     209 |
| Walking Downstairs |    0.9898 | 0.9898 |   0.9898 |     197 |
| Sitting            |    0.8912 | 0.8452 |   0.8676 |     252 |
| Standing           |    0.8673 | 0.9075 |   0.8870 |     281 |
| Laying             |    0.9964 | 1.0000 |   0.9982 |     278 |
| Stand to Sit       |    1.0000 | 0.8571 |   0.9231 |       7 |
| Sit to Stand       |    1.0000 | 1.0000 |   1.0000 |       5 |
| Sit to Lie         |    0.6190 | 0.9286 |   0.7429 |      14 |
| Lie to Sit         |    1.0000 | 0.3077 |   0.4706 |      13 |
| Stand to Lie       |    1.0000 | 0.4000 |   0.5714 |      15 |
| Lie to Stand       |    0.5263 | 1.0000 |   0.6897 |      10 |

The model performs especially well on the six main activities. Performance 
is less consistent for some postural transitions because these classes contain 
far fewer test examples.



## Model Optimization and Deployment

The trained PyTorch model was exported to ONNX and deployed with ONNX Runtime for portable CPU inference. The ONNX model was then quantized from FP32 to INT8 to reduce its storage and computational requirements.




### FP32 vs. INT8 Performance

Both models were evaluated using the same held-out test set and CPU environment.

| Model     | Test Accuracy | Model Size | Mean Latency | P95 Latency |
| --------- | ------------: | ---------: | -----------: | ----------: |
| FP32 ONNX |        94.12% |   0.014 MB |     0.073 ms |    0.081 ms |
| INT8 ONNX |        94.58% |   0.059 MB |     0.026 ms |    0.027 ms |

The comparison measures the trade-off between prediction quality and deployment efficiency.
INT8 quantization produced a **2.78× inference speedup** while preserving model accuracy. 
Test accuracy increased slightly by **0.46 percentage points**, indicating that quantization 
did not cause measurable accuracy degradation.

The INT8 file was approximately **4.1× larger** than the FP32 file. Because this CNN is already
extremely small, the additional quantization operators and metadata outweighed the reduction 
in weight storage. Quantization therefore improved latency but did not reduce file size for 
this model.



## Inference Service

The optimized ONNX model is served through a FastAPI application. The API:

* Loads the model once when the service starts
* Validates incoming sensor data
* Accepts a window of shape `128 × 6`
* Runs inference with ONNX Runtime
* Returns the predicted activity and class probabilities

FastAPI also provides an interactive interface for testing the prediction endpoint.

![FastAPI inference API](reports/figures/fastapi_docs.png)



## Containerization

The inference service is packaged as a Docker image containing the application code, ONNX model, and runtime dependencies. This provides a reproducible deployment environment and allows the API to run consistently across compatible systems.

## Experiment Tracking

MLflow is used to track the FP32 and INT8 evaluation runs. Recorded metrics include:

* Test accuracy
* Macro F1-score
* Model size
* Mean inference latency
* Inference throughput


![FastAPI inference API](reports/figures/mlflow_comparison.png)



This makes the effect of quantization visible and keeps optimization results reproducible and comparable.




## Future Improvements

* **Improve transition recognition:** Apply class-weighted loss, focal loss, or balanced sampling to reduce the effect of the large class imbalance between common activities and short postural transitions.

* **Evaluate alternative architectures:** Compare the baseline 1D CNN with a temporal convolutional network or CNN-LSTM model that may capture longer temporal patterns during transitions.

* **Tune model hyperparameters:** Evaluate different window sizes, convolutional filters, learning rates, and weight decay values using subject-wise validation.

* **Native C++ inference:** Implement ONNX Runtime inference in C++ to remove the Python runtime dependency and support integration with embedded applications.
