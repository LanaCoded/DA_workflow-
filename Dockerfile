# Enterprise AutoML Dockerfile
# 3.12+ required: the codebase uses PEP 701 nested f-strings (dashboard.py).
FROM python:3.12-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PORT=8000

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set work directory
WORKDIR /app

# Install dependencies first (for layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir gunicorn uvicorn fastapi pydantic

# Copy the rest of the project and install the package (registers the `automl` CLI)
COPY . /app/
RUN pip install --no-cache-dir -e .

# Expose FastAPI port
EXPOSE $PORT

# Production entrypoint
CMD ["gunicorn", "automl.serving.api:app", "--workers", "4", "--worker-class", "uvicorn.workers.UvicornWorker", "--bind", "0.0.0.0:8000"]
