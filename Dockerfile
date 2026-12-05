# Pinned base image (exact Python patch release + Debian release).
FROM python:3.11.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Dependencies first (cached layer); hash-locked, wheels only -> reproducible.
COPY requirements.lock .
RUN pip install --require-hashes --only-binary=:all: -r requirements.lock

COPY pyproject.toml ./
COPY src ./src
COPY tests ./tests
COPY data ./data

ENTRYPOINT ["python", "-m", "bondengine"]
CMD ["run"]
