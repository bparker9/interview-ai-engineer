FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin

WORKDIR /app

COPY pyproject.toml uv.lock ./

RUN uv sync --frozen --no-dev --no-install-project

COPY . . 

RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"
