FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libpq-dev \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt

COPY src/ ./src/
COPY alembic/ ./alembic/
COPY alembic.ini .
COPY models/ ./models/
COPY models_ai4i/ ./models_ai4i/
COPY dashboard/ ./dashboard/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Default: run migrations then start the server.
# Docker Compose overrides this with its own command; this CMD is used
# when the image is run standalone (e.g. ECS Fargate task).
CMD ["sh", "-c", "alembic upgrade head && uvicorn src.serving.main:app --host 0.0.0.0 --port 8000"]
