# Use official lightweight Python 3.11 image
FROM python:3.11-slim

# Prevent Python from writing .pyc files and enable immediate stdout/stderr flushing
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

# Install curl for container health check
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend application code and research modules
COPY backend/ ./backend/
COPY research/ ./research/

# Copy baseline model weights, scaler, and active model configuration
COPY saved_models/ ./saved_models/

# Copy bundled sample traces for 1-click live evaluation
COPY samples/ ./samples/

# Copy frontend static assets (HTML, CSS, JS, libs)
COPY frontend/ ./frontend/

# Create runtime directories for working data and ephemeral uploads
RUN mkdir -p dataset/researcher/benign dataset/researcher/ransomware \
    uploaded_datasets/approved uploaded_datasets/pending uploaded_datasets/rejected \
    backend/uploaded_temp

# Expose default application port
EXPOSE 8080 10000

# Start FastAPI application dynamically resolving the cloud host's $PORT
CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8080}"]
