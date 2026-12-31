# Hugging Face Spaces Docker Build — G-RADIX Radiology AI
# Single container, port 8000 — serves BOTH built React UI and FastAPI AI backend.
# Git repo stays ~5 MB; model assets download automatically from public peterhan91/CLEAR.

# Stage 1: Build React + TypeScript frontend
FROM node:22-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python AI backend + single-port static SPA server
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    HOME=/app/home \
    TORCH_HOME=/app/home/.cache/torch \
    HF_HOME=/app/home/.cache/huggingface \
    XDG_CACHE_HOME=/app/home/.cache \
    GRADIX_DB_PATH=/app/data/clear_hospital.db \
    GRADIX_UPLOADS_DIR=/app/data/uploads

WORKDIR /app

# Minimal OS packages needed by image/PDF libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU PyTorch (works on Hugging Face CPU Basic 16 GB RAM)
COPY requirements-deploy.txt ./
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-deploy.txt

# Copy runtime application code + tiny summary JSONs required by Model Metrics
COPY backend/ ./backend/
COPY src/ ./src/
COPY evaluation/metrics/ ./evaluation/metrics/
COPY dataset/processed/exploration_summary.json ./dataset/processed/exploration_summary.json
COPY dataset/splits/split_metadata.json ./dataset/splits/split_metadata.json
COPY models/ ./models/
COPY download_assets.py ./download_assets.py

# Copy built frontend SPA from Stage 1
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Download official pretrained weights & pre-warm TorchXRayVision into the image
RUN mkdir -p /app/data/uploads/xrays /app/data/uploads/reports /app/data/uploads/pdfs /app/data/uploads/heatmaps /app/data/uploads/reference \
    /app/home/.cache/torch /app/home/.cache/huggingface /app/home/.torchxrayvision \
    && python download_assets.py \
    && rm -rf /app/home/.cache/huggingface \
    && cp -r backend/uploads/reference/* /app/data/uploads/reference/ 2>/dev/null || true \
    && chmod -R 777 /app/data /app/home /app/models/pretrained/clear

EXPOSE 8000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
