# Reproducible Docker Image for Vietnamese Speech Quality Assessment & Fault Localization
# Course: IT3320E - Introduction to Deep Learning (20261) - SoICT, HUST
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app:/app/src \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install CPU PyTorch first for compact image size, then project dependencies + Gradio
RUN pip install --upgrade pip && \
    pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt pyproject.toml ./
RUN pip install -r requirements.txt && pip install gradio pytest

COPY src ./src
COPY scripts ./scripts
COPY tests ./tests
COPY samples ./samples
COPY app_gradio.py README.md checkpoints_manifest.json ./

EXPOSE 7860

CMD ["python", "app_gradio.py"]
