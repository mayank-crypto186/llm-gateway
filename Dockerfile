FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /srv

# Install dependencies first so Docker caches this layer until requirements.txt changes
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --timeout 120 -r requirements.txt

# Run as a non-root user
RUN useradd --create-home --uid 10001 appuser
COPY --chown=appuser:appuser app ./app
COPY --chown=appuser:appuser scripts ./scripts

FROM base AS test
COPY requirements-dev.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --timeout 120 -r requirements-dev.txt
COPY --chown=appuser:appuser tests ./tests
COPY --chown=appuser:appuser data/paraphrase_pairs.jsonl data/dev.jsonl data/test.jsonl ./data/
COPY --chown=appuser:appuser db/migrations/003_semantic_cache.sql ./db/migrations/
COPY --chown=appuser:appuser tools ./tools
COPY --chown=appuser:appuser \
    loadtests/__init__.py \
    loadtests/bounds.py \
    loadtests/verify_limiter.py \
    loadtests/limiter_oracle.py \
    loadtests/quota.py \
    loadtests/locust_support.py \
    ./loadtests/
COPY pytest.ini .
USER appuser
RUN python -m pytest -p no:cacheprovider --collect-only -q
CMD ["python", "-m", "pytest", "-p", "no:cacheprovider", "-q"]

FROM base AS runtime
ENV PIP_NO_CACHE_DIR=1
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
