FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    RUNTIME_DIR=/app/runtime \
    YOLO_MODEL=/app/models/yolo11n.pt \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    INFERENCE_DEVICE=cpu \
    HOME=/home/appuser

# System libraries for OpenCV + browser-safe H.264 FFmpeg encoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user compatible with Hugging Face Spaces Docker SDK
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Install CPU-only PyTorch wheels first to avoid multi-GB CUDA dependencies
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu \
        torch torchvision

COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy only application code (weights, reference footage, and .env are excluded via .dockerignore)
COPY app ./app

# Writable directories for runtime temp jobs, Ultralytics settings, and runtime model download
RUN mkdir -p /app/runtime /app/models /tmp/Ultralytics && \
    chown -R appuser:appuser /app /tmp/Ultralytics

USER appuser

EXPOSE 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
