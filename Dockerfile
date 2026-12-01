FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /bin/uv

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    XDG_CACHE_HOME=/cache

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev

# Non-root user (compose overrides the uid/gid with the host user's). /cache holds the rtmlib
# model cache (downloaded on first use) and is world-writable so any uid can use it.
RUN useradd --create-home --uid 1000 securita \
    && mkdir -p /app/data /app/clips /cache \
    && chown securita:securita /app/data /app/clips \
    && chmod 1777 /cache
USER securita

ENTRYPOINT ["uv", "run", "--no-sync", "securita"]
CMD ["--help"]
