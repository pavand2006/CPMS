FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ENVIRONMENT=production \
    MODEL_DIR=/app/models \
    MODEL_DIR_AI4I=/app/models_ai4i \
    PORT=8000

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt constraints.txt ./
RUN pip install --no-cache-dir -r requirements.txt -c constraints.txt

COPY src/ ./src/
COPY alembic/ ./alembic/
COPY alembic.ini ./
COPY dashboard/ ./dashboard/
COPY scripts/ ./scripts/

# Package only validated Stage 05B serving bundles (verified fail-closed below)
COPY runtime_artifacts/models/ /app/models/
COPY runtime_artifacts/models_ai4i/ /app/models_ai4i/
RUN python scripts/verify_serving_bundle.py

RUN useradd --create-home --uid 10001 cpms \
    && chown -R cpms:cpms /app
USER cpms

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health')" || exit 1

CMD ["python", "scripts/start_prod.py"]
