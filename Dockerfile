FROM python:3.12-slim AS dependencies

WORKDIR /opt/locallife
COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir uv==0.12.2 \
    && uv sync --locked --no-dev --python /usr/local/bin/python

FROM python:3.12-slim

ENV PATH="/opt/locallife/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /opt/locallife
COPY --from=dependencies /opt/locallife/.venv .venv
COPY app/ app/
COPY --chown=10001:10001 frontend/ frontend/
COPY scripts/upgrade_database.py scripts/upgrade_database.py

USER 10001:10001
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8081"]
