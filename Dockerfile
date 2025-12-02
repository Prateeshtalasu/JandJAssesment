# Use Python base image
FROM python:3.10-slim

# Environment settings
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DEBIAN_FRONTEND=noninteractive

# Working directory
WORKDIR /app

# Install dependencies: wget, curl, build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget \
    curl \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Create models directory
RUN mkdir -p /app/models

# Download the Mistral 7B GGUF model
RUN wget -O /app/models/mistral-7b-instruct-v0.1.Q4_K_M.gguf \
    https://huggingface.co/TheBloke/Mistral-7B-Instruct-v0.1-GGUF/resolve/main/mistral-7b-instruct-v0.1.Q4_K_M.gguf

# Copy project files
COPY . .

# Environment variable for GPT4All model path
ENV GPT4ALL_MODEL_PATH=/app/models/mistral-7b-instruct-v0.1.Q4_K_M.gguf

# Default run command
CMD ["python", "pipeline.py"]
