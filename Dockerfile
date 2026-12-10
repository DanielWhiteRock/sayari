# One image for every role: api, orchestrator (which runs workers as subprocesses),
# and the one-shot migrate-and-seed step.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

# procps gives pkill, used by the demo that kills a worker mid-flight.
RUN apt-get update \
    && apt-get install -y --no-install-recommends procps \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 app

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

# Dependencies first, so editing source does not reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY seeds ./seeds
COPY scripts ./scripts
RUN uv sync --frozen --no-dev && mkdir -p eval_reports logs requests && chmod 700 requests && chown -R app:app /app

USER app
EXPOSE 8080
CMD ["uvicorn", "--factory", "docpipe.entrypoints.api.app:create_app_from_env", "--host", "0.0.0.0", "--port", "8080"]
