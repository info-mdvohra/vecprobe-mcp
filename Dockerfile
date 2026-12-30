FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir ".[pgvector]"

RUN useradd --create-home --shell /bin/bash vecprobe \
    && mkdir -p /app/.vecprobe \
    && chown -R vecprobe:vecprobe /app

USER vecprobe

EXPOSE 8080

CMD ["vecprobe", "serve", "--transport", "http", "--host", "0.0.0.0", "--port", "8080"]
