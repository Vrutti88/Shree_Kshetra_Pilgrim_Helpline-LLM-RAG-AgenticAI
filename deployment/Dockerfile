# Dockerfile for Shree Kshetra Pilgrim Helpline Stateless Agent Service
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MAX_CONCURRENT_TURNS_PER_CONTAINER=40

WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source and local demonstration knowledge base
COPY src/ ./src/
COPY data/ ./data/

# Expose FastAPI webhook & health-probe port
EXPOSE 8000

# Container liveness check against FastAPI /health endpoint (45s cold-start grace period)
HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

# Run persistent FastAPI webhook service via Uvicorn
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
