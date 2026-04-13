# FROM python:3.13-slim

# COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin

# WORKDIR /app

# COPY . . 

# RUN uv sync --frozen --no-dev

# RUN uv pip install .

# ENV PATH="/app/.venv/bin:$PATH"

# CMD ["uvicorn", "fda_regulations.app.app:app", "--host", "0.0.0.0", "--port", "8000"]

FROM python:3.13-slim

# 1. Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin

WORKDIR /app

# 2. Copy the full project (including src and pyproject.toml)
COPY . . 

# 3. Sync dependencies AND install the current project as a package
# uv sync automatically handles the 'src' layout if pyproject.toml is correct
RUN uv sync --frozen --no-dev

# 4. Use uv run to ensure you are using the virtualenv created by uv
ENV PATH="/app/.venv/bin:$PATH"

# Now 'fda_regulations' is a valid top-level module
CMD ["uvicorn", "fda_regulations.app.app:app", "--host", "0.0.0.0", "--port", "8000"]