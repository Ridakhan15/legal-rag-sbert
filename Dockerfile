FROM python:3.11-slim

WORKDIR /app

# System deps needed by torch/faiss wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY api/ ./api/
COPY data/embeddings/ ./data/embeddings/
COPY models/fine_tuned/ ./models/fine_tuned/

ENV PYTHONUNBUFFERED=1
EXPOSE 8000

# Cloud Run sets $PORT; fall back to 8000 for local docker run
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
