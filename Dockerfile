
# ============================================
# Speech-to-Intent Voice Assistant - Dockerfile
# ============================================

FROM python:3.11-slim

# Prevent Python from writing .pyc files and enable unbuffered output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libsndfile1 \
    ffmpeg \
    curl \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir --timeout=300 --retries=3 -r requirements.txt

# Pre-download faster-whisper model during build
RUN python -c "\
from faster_whisper import WhisperModel; \
print('Downloading faster-whisper tiny.en...'); \
m = WhisperModel('tiny.en', device='cpu', compute_type='int8'); \
print('ASR model downloaded successfully.'); \
"

# Pre-download DistilBERT NLI model during build
RUN python -c "\
from transformers import pipeline; \
print('Downloading DistilBERT NLI model...'); \
p = pipeline('zero-shot-classification', model='typeform/distilbert-base-uncased-mnli', device=-1); \
print('Intent model downloaded successfully.'); \
"

# Pre-download Piper voice model during build
RUN mkdir -p /app/models/piper && \
    wget -q -O /app/models/piper/en_US-lessac-low.onnx \
      "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/low/en_US-lessac-low.onnx" && \
    wget -q -O /app/models/piper/en_US-lessac-low.onnx.json \
      "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/low/en_US-lessac-low.onnx.json" && \
    echo "Piper voice model downloaded successfully." || \
    echo "Piper voice download failed - will use fallback TTS"

# Copy application code
COPY . .

# Create required directories
RUN mkdir -p /app/models /app/results /app/benchmark

# Expose port
EXPOSE 8000

# Health check - validates GET /health returns {"status":"ok"}
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the application
CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
