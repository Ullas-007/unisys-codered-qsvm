# Stage 1: Build React + Vite dashboard under /dashboard/
FROM node:22-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
ENV VITE_BASE_PATH=/dashboard/
RUN npm run build

# Stage 2: Python FastAPI runtime serving 3D tour (/), dashboard (/dashboard/), and API (/api/*)
FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libgomp1 is required by XGBoost and PennyLane-Lightning OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy backend modules and 3D tour static files
COPY *.py *.csv *.html *.css *.js *.svg *.png ./
COPY hqnn_fraud/ ./hqnn_fraud/

# Copy built React dashboard from Stage 1
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Pre-train Two-Stage model artifacts at image build time so Render cold starts take <1s
RUN python serve_api.py --train-artifacts --stage1-model soft_voting --w-lr 0.25 --w-xgb 0.75

EXPOSE 8000
CMD ["sh", "-c", "uvicorn serve_api:app --host 0.0.0.0 --port ${PORT:-8000}"]
