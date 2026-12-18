FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed \
    FLASHRANK_CACHE_DIR=/app/.cache/flashrank

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY benchmark_memory.py .

CMD ["python", "benchmark_memory.py"]
