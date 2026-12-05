# syntax=docker/dockerfile:1
FROM python:3.12.8-slim-bookworm AS base
ENV PYTHONHASHSEED=0
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV OMP_NUM_THREADS=1
ENV OPENBLAS_NUM_THREADS=1
ENV MKL_NUM_THREADS=1
ENV TZ=UTC
ENV LC_ALL=C.UTF-8
ENV PIP_ONLY_BINARY=:all:
ENV PIP_NO_CACHE_DIR=1
WORKDIR /app

FROM base AS test
COPY requirements.lock requirements-dev.lock ./
RUN pip install --require-hashes -r requirements-dev.lock
COPY pyproject.toml ./
COPY src ./src
COPY data ./data
COPY tests ./tests
RUN pip install --no-deps -e .
CMD ["pytest", "-q"]

FROM base AS runtime
COPY requirements.lock ./
RUN pip install --require-hashes -r requirements.lock
COPY pyproject.toml ./
COPY src ./src
COPY data ./data
RUN pip install --no-deps .
RUN useradd -m app && mkdir -p /out && chown app /out
USER app
CMD ["yubi-bonds", "demo", "--out", "/out"]
