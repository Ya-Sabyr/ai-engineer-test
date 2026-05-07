FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv

RUN pip install --no-cache-dir uv==0.5.11

WORKDIR /app

COPY pyproject.toml uv.lock ./

# Always require the lockfile to match — rebuilding a Vercel-style preview
# off an out-of-sync uv.lock should fail loudly rather than silently
# resolving to different versions in production. If you're iterating on
# deps locally, run `uv lock` to refresh before rebuilding.
RUN uv sync --no-dev --frozen

COPY src ./src

RUN mkdir -p /app/data

ENV PATH="/opt/venv/bin:$PATH" \
    MEMORY_DATABASE_PATH=/app/data/memory.db \
    PYTHONPATH=/app/src

EXPOSE 8080

CMD ["uvicorn", "memory.app:app", "--host", "0.0.0.0", "--port", "8080"]
