FROM python:3.12-slim

WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY pyproject.toml .
COPY src ./src
RUN pip install --no-cache-dir --no-deps .

COPY api ./api
COPY artifacts/models/cnn1d_int8.onnx ./artifacts/models/cnn1d_int8.onnx
COPY data/processed/normalization_stats.npz ./data/processed/normalization_stats.npz

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
