# Multi-stage build: React frontend + FastAPI/Chroma backend on one public URL
FROM node:20-alpine AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/backend \
    VECTOR_DB_PATH=/app/backend/vector_store \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    EMBEDDING_BACKEND=fastembed \
    APP_ENV=production

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY backend/ /app/backend/
COPY --from=frontend /frontend/dist /app/frontend/dist

# Bake the ONNX embedding model + Chroma index into the image so free-tier
# cold starts serve traffic immediately without downloads or re-embedding.
RUN EMBEDDING_THREADS=4 python -c "from app.services.vector_store import VectorStore; print(VectorStore().index_documents(force=True))"

EXPOSE 8000
HEALTHCHECK --interval=60s --timeout=10s --start-period=90s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
