# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.13.10 AS uv
FROM python:3.12-slim AS build
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev
COPY studio/ studio/

FROM build AS test
COPY tests/ tests/
RUN uv sync --locked && uv run --locked --no-sync pytest -q

FROM python:3.12-slim AS runtime
WORKDIR /app
ENV XDG_STATE_HOME=/state PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN install -d -o 1000 -g 1000 /state
COPY --from=build /app/.venv /app/.venv
COPY --from=build /app/studio /app/studio
USER 1000:1000
EXPOSE 8765
CMD ["/app/.venv/bin/uvicorn", "studio.main:app", "--host", "0.0.0.0", "--port", "8765", "--workers", "1"]
