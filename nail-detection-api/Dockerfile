# Use Python base image
FROM python:3.10-slim

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYOPENGL_PLATFORM=osmesa
ENV PYTHONUNBUFFERED=1

# Use Aliyun mirror for apt
RUN sed -i 's/deb.debian.org/mirrors.aliyun.com/g' /etc/apt/sources.list.d/debian.sources

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgl1-mesa-dev \
    libglu1-mesa-dev \
    libosmesa6-dev \
    libegl1-mesa-dev \
    libglew-dev \
    libglfw3 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Install PyTorch CPU version
RUN pip install --no-cache-dir torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cpu

# Copy requirements first
COPY requirements.txt .

# Install Python dependencies with timeout
RUN pip install --no-cache-dir --timeout 300 -r requirements.txt

# Install WiLoR-mini
RUN pip install --no-cache-dir --timeout 300 git+https://github.com/warmshao/WiLoR-mini

# Copy application code only
COPY app/ ./app/

# Create directories for mounted models
RUN mkdir -p /app/pretrained_models /app/mano_data

# Expose port
EXPOSE 8000

# Run the application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
